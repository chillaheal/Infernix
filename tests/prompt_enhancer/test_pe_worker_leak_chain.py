"""The release diagnostic has to name the dictionary KEY, the owning class and nothing of its own.

serve's /unload asks the worker to hand the card back, and the worker's release reports what is still
alive by shape and by its owners: "release left 1972 MiB live on the device: (248320, 4096) bfloat16
1940 MiB in list<-list_iterator,dict" -- the lm_head weight, 1.9 GiB, which is the one block that makes
the release ask its parent for a whole fresh process image (measured cost: 19 s on top of the 14 s load).

That report is a chain, and the actionable end of it is the dict entry inside the owning module.
gc.collect() cannot free what a live dict points at -- the worker already collects twice -- so the fix is
a pop(), and a pop() needs the key AND the object to pop it from. describe_owner_chain is the walk that
finds them: it starts at the tensor, walks gc referrers upward and prints one line per edge, naming the
dict key, the list index, the iterator's sequence and the instance whose __dict__ holds the dict, with
that instance's class. A report that says "a dict" is the report the worker already had.

The measured chain this is written against (port tree worker, PE_LEAK_DIAG=4, 2026-12-28 20:27) is
"dict --[value at key 'weight']--> tensor", "dict --[value at key '_parameters']--> dict",
"Linear --[attribute '_parameters', ...]--> dict": an nn.Module graph, module.__dict__['_parameters']
['weight']. The tests build that shape, because that is the shape the release has to act on.

Two filters keep the report readable, and both are tested here: frames (every local in the calling frame
is a referrer, and a frame is not something you can pop) and the caller's own snapshot list (the walk
reads gc.get_objects(), and that list refers to every object in the process -- reporting it wastes the
depth budget on the diagnostic itself).

No torch here: the walker is pure Python over gc.

The leaf is an instance of a small class, not a bare object(). gc.get_referrers can only answer for
GC-tracked objects, and CPython untracks a container whose contents are all untracked -- so a leaf made
with object() sits in a dict that gc has forgotten, and the walk correctly finds nothing. A real torch
tensor is tracked, which is why the worker's release does find the lm_head weight; the stand-in has to
be tracked too, or the test measures the interpreter's tracking heuristic instead of the walker.
"""

from __future__ import annotations

import gc
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.prompt_enhancer.pe_worker import describe_owner_chain       # noqa: E402


class TensorLike:
    """A GC-tracked stand-in for the surviving tensor (see the module docstring)."""


def who(line):
    """The owner side of an edge: the text left of the arrow, which carries type and id."""
    return line.split("-->")[0]


class OwnerChainTest(unittest.TestCase):
    def test_it_names_the_list_the_iterator_and_the_dict_key(self):
        leaf = TensorLike()
        items = [object(), leaf, object()]
        owner = {"pending": iter(items)}
        next(owner["pending"])                  # one element consumed: not exhausted, so it holds items
        gc.collect()                            # the temporary objects this test made are not the point

        lines = describe_owner_chain(leaf, max_depth=4)

        # One line per edge: "depth=N: <type> id=0x.. --[<how it holds the child>]--> <child label>".
        list_edges = [l for l in lines if "list id=" in who(l) and "list indices [1]" in l]
        self.assertTrue(list_edges, "the list holding the leaf is not reported: %r" % (lines,))
        iter_edges = [l for l in lines
                      if "list_iterator id=" in who(l) and "sequence reference" in l]
        self.assertTrue(iter_edges,
                        "the live list_iterator is not reported: %r" % (lines,))
        key_edges = [l for l in lines
                     if "dict id=" in who(l) and "value at key 'pending'" in l]
        self.assertTrue(key_edges,
                        "the dict entry that owns the iterator is not named: %r" % (lines,))

    def test_it_never_names_a_frame_as_an_owner_and_stops_at_the_depth_it_was_given(self):
        # Two properties the release path depends on. Frames are not owners anybody can pop, so naming
        # one is a bug in the report; and the walk is over the whole object graph of a process holding
        # 11 GiB of tensors, so it has to stop where it was told to. (A "says nothing when nothing holds
        # it" test is not writable: the interpreter's own frame machinery keeps every local in this file
        # in a tuple, tuples in tuples, all the way up to a frame. The caller in unload() has no test
        # harness on the card, which is why the filter is "not a frame", not "nothing at all".)
        leaf = TensorLike()
        items = [leaf]
        owner = {"pending": iter(items)}
        next(owner["pending"])
        gc.collect()

        lines = describe_owner_chain(leaf, max_depth=2)
        self.assertEqual([l for l in lines if "FrameType" in l], [])
        self.assertEqual([l for l in lines if l.startswith("depth=3")], [])
        self.assertTrue([l for l in lines if "list_iterator id=" in who(l)],
                        "the depth 2 walk has to reach the iterator over the list: %r" % (lines,))

    def test_it_names_the_object_whose_attribute_holds_the_dictionary(self):
        # The measured chain of the surviving lm_head weight ends
        # "dict --[value at key 'weight']--> tensor" and "dict --[value at key '_parameters']--> dict".
        # Two dict keys are the shape of an nn.Module: module.__dict__["_parameters"]["weight"]. Naming
        # the dicts is not enough to fix a release -- the operator has to know which object is alive and
        # holding them, so the walk has to cross the attribute edge into the instance and name its class.
        class ModuleLike:                      # what an nn.Module is, for this purpose: a __dict__
            pass

        leaf = TensorLike()
        holder = ModuleLike()
        holder.__dict__["_parameters"] = {"weight": leaf}
        gc.collect()

        lines = describe_owner_chain(leaf, max_depth=3)
        dict_edges = [l for l in lines if "dict id=" in who(l) and "value at key 'weight'" in l]
        self.assertTrue(dict_edges, "the _parameters dict is not reported: %r" % (lines,))
        attr_edges = [l for l in lines
                      if "ModuleLike" in who(l) and "attribute '_parameters'" in l]
        self.assertTrue(attr_edges,
                        "the instance that owns the dict is not named: %r" % (lines,))

    def test_it_excludes_the_containers_the_caller_names_as_its_own(self):
        # The release walk runs over gc.get_objects(), and that list is a referrer of every object in the
        # process -- in the measured window it filled the report with "list --[list indices [533878]]-->"
        # lines about the walk's own snapshot. The caller passes the ids to leave out, and the walk has to
        # honour them, at every depth.
        leaf = TensorLike()
        real_owner = {"weight": leaf}
        snapshot = [real_owner]                  # stands in for the caller's gc.get_objects() list
        gc.collect()

        lines = describe_owner_chain(leaf, max_depth=4, exclude=(id(snapshot),))
        snap = "list id=0x%x" % id(snapshot)
        self.assertEqual([l for l in lines if snap in l], [],
                         "the caller's snapshot list is reported as an owner: %r" % (lines,))
        self.assertTrue([l for l in lines
                         if "dict id=" in who(l) and "value at key 'weight'" in l],
                        "excluding the snapshot must not cut off the real chain: %r" % (lines,))

    def test_a_key_it_prints_is_the_key_the_owner_dict_actually_has(self):
        # The whole point of the report is that it can be pasted into owner.pop(key, None).
        leaf = TensorLike()
        items = [leaf]
        owner = {"weight_iter": iter(items)}
        next(owner["weight_iter"])
        gc.collect()

        lines = describe_owner_chain(leaf, max_depth=4)
        keys = [l.split("value at key ")[1].split("'")[1] for l in lines
                if "value at key " in l and "dict id=" in who(l)]
        self.assertIn("weight_iter", keys)
        self.assertIn("weight_iter", owner)     # the pop target is real, not a paraphrase


if __name__ == "__main__":
    unittest.main(verbosity=2)
