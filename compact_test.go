package appendstore

import (
	"errors"
	"fmt"
	"path/filepath"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// COMPACTION MUST NOT STALL READERS.
//
// Compaction used to hold the exclusive store lock for the entire rewrite —
// every live record read off disk and appended to a new log — so a large store
// meant minutes during which every Get blocked. Measured in a decypharr
// deployment as a roughly two minute API blackout, triggered by a repair sweep
// spiking the dead ratio and firing the automatic compaction ticker.
//
// This asserts the property that fixes it: reads keep completing WHILE a
// compaction rewrites the log. It is deliberately a liveness assertion and not
// a timing one — no wall-clock threshold to go flaky on CI — so against the old
// implementation it fails by blocking until the timeout rather than by being
// merely slow.
func TestCompactionDoesNotBlockReaders(t *testing.T) {
	store := openTestStore(t, filepath.Join(t.TempDir(), "store.db"))

	const keys = 400
	for i := range keys {
		if err := store.Put(fmt.Sprintf("key-%04d", i), []byte(fmt.Sprintf("value-%04d", i)), nil); err != nil {
			t.Fatalf("put: %v", err)
		}
	}
	// Overwrite everything so there is real dead weight to compact away.
	for i := range keys {
		if err := store.Put(fmt.Sprintf("key-%04d", i), []byte(fmt.Sprintf("v2-%04d", i)), nil); err != nil {
			t.Fatalf("overwrite: %v", err)
		}
	}

	// Deterministic rather than timing-based: the seam fires at the point where
	// the old implementation held the exclusive lock. A read issued from another
	// goroutine there must complete.
	var reads atomic.Int64
	compactionYield = func() {
		// Buffered, and nothing in the goroutine touches t: when this assertion
		// fails the reader is still blocked, and it must neither stall on the
		// send nor log after the test has finished.
		result := make(chan error, 1)
		go func() {
			if _, err := store.Get("key-0000"); err != nil {
				result <- fmt.Errorf("get during compaction: %w", err)
				return
			}
			if !store.Exists("key-0001") {
				result <- errors.New("exists during compaction: key-0001 missing")
				return
			}
			reads.Add(1)
			result <- nil
		}()
		select {
		case err := <-result:
			if err != nil {
				t.Error(err)
			}
		case <-time.After(10 * time.Second):
			t.Error("a read could not complete while compaction was rewriting the log; the store lock is " +
				"held across the rewrite, which is what blacked out the API for two minutes")
		}
	}
	t.Cleanup(func() { compactionYield = nil })

	if err := store.Compact(); err != nil {
		t.Fatalf("compact: %v", err)
	}
	if reads.Load() == 0 {
		t.Fatal("no read completed during the compaction")
	}

	// And the data survived.
	for i := range keys {
		got, err := store.Get(fmt.Sprintf("key-%04d", i))
		if err != nil {
			t.Fatalf("get after compaction: %v", err)
		}
		if want := fmt.Sprintf("v2-%04d", i); string(got) != want {
			t.Fatalf("key-%04d = %q, want %q", i, got, want)
		}
	}
}

// WRITES THAT LAND DURING A COMPACTION MUST SURVIVE IT.
//
// This is what the old exclusive lock bought. With the rewrite no longer
// holding it, a concurrent Put appends to the OLD log after the snapshot was
// taken, and the swap would drop it unless phase 3 copies it across. The same
// goes for an overwrite, whose new record must win over the copy the snapshot
// pass already made.
func TestCompactionPreservesWritesMadeWhileItRuns(t *testing.T) {
	store := openTestStore(t, filepath.Join(t.TempDir(), "store.db"))

	const keys = 300
	for i := range keys {
		if err := store.Put(fmt.Sprintf("key-%04d", i), []byte("original"), nil); err != nil {
			t.Fatalf("put: %v", err)
		}
	}
	for i := range keys {
		if err := store.Put(fmt.Sprintf("key-%04d", i), []byte("second"), nil); err != nil {
			t.Fatalf("overwrite: %v", err)
		}
	}

	// The seam parks the rewrite so these mutations are guaranteed to land
	// between the snapshot and the swap, instead of relying on scheduling.
	compactionYield = func() {
		for i := range 50 {
			if err := store.Put(fmt.Sprintf("late-%04d", i), []byte("late"), nil); err != nil {
				t.Errorf("late put: %v", err)
				return
			}
		}
		for i := range 20 {
			if err := store.Put(fmt.Sprintf("key-%04d", i), []byte("overwritten late"), nil); err != nil {
				t.Errorf("late overwrite: %v", err)
				return
			}
		}
		for i := 20; i < 40; i++ {
			if err := store.Delete(fmt.Sprintf("key-%04d", i)); err != nil {
				t.Errorf("late delete: %v", err)
				return
			}
		}
	}
	t.Cleanup(func() { compactionYield = nil })

	if err := store.Compact(); err != nil {
		t.Fatalf("compact: %v", err)
	}

	check := func(key, want string) {
		t.Helper()
		got, err := store.Get(key)
		if err != nil {
			t.Fatalf("get %s: %v", key, err)
		}
		if string(got) != want {
			t.Fatalf("%s = %q, want %q", key, got, want)
		}
	}
	for i := range 50 {
		check(fmt.Sprintf("late-%04d", i), "late")
	}
	for i := range 20 {
		check(fmt.Sprintf("key-%04d", i), "overwritten late")
	}
	for i := 20; i < 40; i++ {
		key := fmt.Sprintf("key-%04d", i)
		if _, err := store.Get(key); err == nil {
			t.Fatalf("%s came back after being deleted during the compaction", key)
		}
		if store.Exists(key) {
			t.Fatalf("%s is still indexed after being deleted during the compaction", key)
		}
	}
	for i := 40; i < keys; i++ {
		check(fmt.Sprintf("key-%04d", i), "second")
	}
	if got, want := store.Len(), keys-20+50; got != want {
		t.Fatalf("len = %d, want %d", got, want)
	}

	// The reconciliation has to hold up across a restart too: the index is
	// rebuilt from the compacted log, so a record the swap should have dropped
	// or replaced would reappear here.
	if err := store.Sync(); err != nil {
		t.Fatalf("sync: %v", err)
	}
	if err := store.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}
	reopened := openTestStore(t, store.log.path)
	if got, want := reopened.Len(), keys-20+50; got != want {
		t.Fatalf("len after reopen = %d, want %d", got, want)
	}
	for i := 20; i < 40; i++ {
		if reopened.Exists(fmt.Sprintf("key-%04d", i)) {
			t.Fatalf("key-%04d came back after reopening the compacted log", i)
		}
	}
}

// Secondary indexes must be reconciled with the same care as the primary one:
// an entry copied by the snapshot pass and then deleted has to leave the
// attribute buckets as well.
func TestCompactionReconcilesSecondaryIndexes(t *testing.T) {
	store := openTestStore(t, filepath.Join(t.TempDir(), "store.db"))

	for i := range 60 {
		options := &PutOptions{Attributes: map[string]string{"category": "movies", "status": "queued"}}
		if err := store.Put(fmt.Sprintf("k-%03d", i), []byte("v"), options); err != nil {
			t.Fatalf("put: %v", err)
		}
	}
	compactionYield = func() {
		for i := range 10 {
			if err := store.Delete(fmt.Sprintf("k-%03d", i)); err != nil {
				t.Errorf("late delete: %v", err)
				return
			}
		}
		for i := 10; i < 20; i++ {
			options := &PutOptions{Attributes: map[string]string{"category": "movies", "status": "done"}}
			if err := store.Put(fmt.Sprintf("k-%03d", i), []byte("v"), options); err != nil {
				t.Errorf("late status change: %v", err)
				return
			}
		}
	}
	t.Cleanup(func() { compactionYield = nil })

	if err := store.Compact(); err != nil {
		t.Fatalf("compact: %v", err)
	}
	if got := store.CountBy("category", "movies"); got != 50 {
		t.Fatalf("category=movies count = %d, want 50", got)
	}
	if got := store.CountBy("status", "queued"); got != 40 {
		t.Fatalf("status=queued count = %d, want 40", got)
	}
	if got := store.CountBy("status", "done"); got != 10 {
		t.Fatalf("status=done count = %d, want 10", got)
	}
}

// The lock-free rewrite reads the old log while other goroutines append to it
// and read from it through the memory map. Under -race this is the test that
// says the two read paths do not share state.
func TestCompactionRunsAlongsideTraffic(t *testing.T) {
	oldSlack := defaultMapSlack
	defaultMapSlack = 4 << 10 // force remaps under the compaction
	t.Cleanup(func() { defaultMapSlack = oldSlack })

	store := openTestStore(t, filepath.Join(t.TempDir(), "store.db"))
	for i := range 200 {
		if err := store.Put(fmt.Sprintf("seed-%04d", i), []byte("seed"), nil); err != nil {
			t.Fatalf("seed put: %v", err)
		}
	}

	stop := make(chan struct{})
	var wg sync.WaitGroup
	var written sync.Map

	for writer := range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; ; i++ {
				select {
				case <-stop:
					return
				default:
				}
				key := fmt.Sprintf("w%d-%05d", writer, i)
				value := fmt.Sprintf("value-%d-%d", writer, i)
				if err := store.Put(key, []byte(value), nil); err != nil {
					t.Errorf("concurrent put: %v", err)
					return
				}
				// Recorded only after the Put returned: a successful write must
				// survive whatever the compaction does with the log.
				written.Store(key, value)
			}
		}()
	}
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; ; i++ {
				select {
				case <-stop:
					return
				default:
				}
				if _, err := store.Get(fmt.Sprintf("seed-%04d", i%200)); err != nil {
					t.Errorf("concurrent get: %v", err)
					return
				}
				store.Len()
			}
		}()
	}

	for range 3 {
		if err := store.Compact(); err != nil {
			t.Fatalf("compact under traffic: %v", err)
		}
	}
	close(stop)
	wg.Wait()

	count := 0
	written.Range(func(key, value any) bool {
		count++
		got, err := store.Get(key.(string))
		if err != nil {
			t.Fatalf("a write that succeeded during compaction was lost: %s: %v", key, err)
			return false
		}
		if string(got) != value.(string) {
			t.Fatalf("%s = %q, want %q", key, got, value)
			return false
		}
		return true
	})
	if count == 0 {
		t.Fatal("no concurrent writes were recorded")
	}
	for i := range 200 {
		if _, err := store.Get(fmt.Sprintf("seed-%04d", i)); err != nil {
			t.Fatalf("seed key lost: %v", err)
		}
	}
}
