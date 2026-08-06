package appendstore

import (
	"fmt"
	"path/filepath"
	"sync"
	"testing"
)

// REGRESSION GUARD, NOT A REPRODUCTION.
//
// These pin one invariant: if a key resolves, it must also be listed. Nothing
// below demonstrates a live defect — both cases pass, and they exist so that a
// future change to the index cannot quietly break the agreement.
//
// The invariant is what callers actually depend on. A point lookup answers
// Exists and Get, while every listing path — Keys, ForEach, and compaction's
// own copy pass — walks KeysSortedByOffset. If the two disagree, an entry is
// simultaneously present for a duplicate check and invisible to every scan:
// it can neither be surfaced nor re-added.
//
// It is not obviously guaranteed by construction. KeysSortedByOffset serves a
// cached slice whenever "!sortedDirty && len(sortedKeys) == len(entries)" — a
// length comparison standing in for a membership comparison, which a delete
// paired with an insert nets out to. That shape is why the guard is here.
//
// The original of this test, in decypharr, chased a suspected lock-ordering
// race: that index kept the primary map lock-free and mutated it outside the
// mutex guarding sortedDirty/sortedKeys, so the two could genuinely diverge in
// flight. Fifteen hundred concurrent rounds disproved it. This index has no
// such split — it is a plain map with no internal locking, and Store provides
// every bit of synchronization — so the concurrent form of the test would only
// be exercising a contract this package does not offer. The mechanism did not
// port; the invariant did, and the concurrency is applied at the Store level
// below, where it is supported.
func TestIndexExistsImpliesIterable(t *testing.T) {
	const (
		steadyKeys = 64
		rounds     = 300
	)

	idx := newIndex([]string{"category"})
	entryFor := func(i int) *indexEntry {
		return &indexEntry{
			Offset:       int64(i*128) + 32,
			Size:         64,
			RecordOffset: int64(i * 128),
			StoredSize:   128,
			Attributes:   map[string]string{"category": "movies"},
		}
	}

	// Steady-state population, then prime the sorted cache so it starts clean.
	for i := range steadyKeys {
		idx.Put(fmt.Sprintf("steady-%03d", i), entryFor(i))
	}
	_ = idx.KeysSortedByOffset()

	for round := range rounds {
		victim := fmt.Sprintf("steady-%03d", round%steadyKeys)
		arrival := fmt.Sprintf("arrival-%04d", round)

		// A delete and an insert that net out to the same length — the shape an
		// entry rolled back and immediately re-added under the same key
		// produces, and the one that would satisfy the cached-slice check
		// against stale membership.
		idx.Delete(victim)
		idx.Put(arrival, entryFor(steadyKeys+round))

		iterable := make(map[string]struct{})
		for _, key := range idx.KeysSortedByOffset() {
			iterable[key] = struct{}{}
		}
		for _, key := range []string{arrival, victim} {
			_, exists := idx.entries[key]
			_, listed := iterable[key]
			if exists && !listed {
				t.Fatalf("round %d: key %q resolves via Get but is absent from KeysSortedByOffset — "+
					"it would be rejected as a duplicate on re-add while never appearing in any listing",
					round, key)
			}
			if !exists && listed {
				t.Fatalf("round %d: key %q was deleted but is still iterable", round, key)
			}
		}
		if got, want := len(iterable), idx.Len(); got != want {
			t.Fatalf("round %d: KeysSortedByOffset listed %d keys, index holds %d", round, got, want)
		}

		// Restore the steady key for the next round.
		idx.Put(victim, entryFor(round%steadyKeys))
	}
}

// The same invariant through the public API, under the concurrency this
// package does support: many goroutines against one Store, serialized by its
// lock. A compaction runs in the middle, because compaction is the one
// operation that builds a second index and swaps it in.
func TestStoreExistsImpliesListed(t *testing.T) {
	store := openTestStore(t, filepath.Join(t.TempDir(), "store.db"))

	const keys = 200
	for i := range keys {
		options := &PutOptions{Attributes: map[string]string{"category": "movies"}}
		if err := store.Put(fmt.Sprintf("key-%04d", i), []byte("value"), options); err != nil {
			t.Fatalf("put: %v", err)
		}
	}

	var wg sync.WaitGroup
	wg.Add(3)
	// Churn that leaves the count where it started: half the keys are deleted
	// and re-added while a compaction rewrites the log underneath.
	go func() {
		defer wg.Done()
		for i := range keys / 2 {
			if err := store.Delete(fmt.Sprintf("key-%04d", i)); err != nil {
				t.Errorf("delete: %v", err)
				return
			}
			options := &PutOptions{Attributes: map[string]string{"category": "movies"}}
			if err := store.Put(fmt.Sprintf("key-%04d", i), []byte("readded"), options); err != nil {
				t.Errorf("re-add: %v", err)
				return
			}
		}
	}()
	go func() {
		defer wg.Done()
		for range 20 {
			store.Keys()
			_ = store.ForEach(func(string, []byte) error { return nil })
		}
	}()
	go func() {
		defer wg.Done()
		if err := store.Compact(); err != nil {
			t.Errorf("compact: %v", err)
		}
	}()
	wg.Wait()

	listed := make(map[string]struct{})
	for _, key := range store.Keys() {
		listed[key] = struct{}{}
	}
	iterated := make(map[string]struct{})
	if err := store.ForEach(func(key string, _ []byte) error {
		iterated[key] = struct{}{}
		return nil
	}); err != nil {
		t.Fatalf("foreach: %v", err)
	}
	for i := range keys {
		key := fmt.Sprintf("key-%04d", i)
		if !store.Exists(key) {
			t.Fatalf("%s went missing across the churn", key)
		}
		if _, ok := listed[key]; !ok {
			t.Fatalf("%s resolves via Exists but Keys does not list it", key)
		}
		if _, ok := iterated[key]; !ok {
			t.Fatalf("%s resolves via Exists but ForEach never reached it", key)
		}
	}
	if got := len(listed); got != keys {
		t.Fatalf("Keys listed %d entries, want %d", got, keys)
	}
	if got := store.CountBy("category", "movies"); got != keys {
		t.Fatalf("secondary index holds %d entries, want %d", got, keys)
	}
}
