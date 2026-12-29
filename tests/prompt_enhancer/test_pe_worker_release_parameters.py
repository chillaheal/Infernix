"""The release has to empty the module's parameter dictionaries, because that is where the weights live.

The release path already deletes the model, undoes the lm_head closure, calls torch._dynamo.reset() and
collects twice -- and the card still answers with 1940 MiB alive: the (248320, 4096) bfloat16 lm_head
weight, which is the one survivor that makes the release ask its parent for a whole fresh process image
(19 s of respawn, on top of the 14 s load, paid by the next edit request).

PE_LEAK_DIAG named the holder in the window at 20:27 (round 11, port tree's worker, build
image-lane-windows-2026.12.11-20-g7656629b6-dirty):

    dict --[value at key 'weight']--> tensor (248320, 4096) bfloat16
    dict --[value at key '_parameters']--> dict
    Linear --[attribute '_parameters', '_buffers', ...]--> dict

An nn.Module keeps its tensors in instance dictionaries: module.__dict__['_parameters']['weight'] and
module.__dict__['_buffers']. Deleting the name `model` drops the model object, and a module the library
memoised somewhere else -- the shared embedding, a cache the release cannot see -- keeps its dictionaries
pointing at the weights, and gc cannot free what a live dict points at. So the release pops the entries
while it still holds the model: clear the parameter and buffer dictionaries of every module in the graph,
then collect.

No torch here. The function is pure Python over the module graph, and the test builds the graph the
measured chain describes: a parent whose _modules holds a Linear-shaped child whose _parameters holds the
survivor.
"""

from __future__ import annotations

import gc
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.prompt_enhancer.pe_worker import release_parameters        # noqa: E402


class TensorLike:
    """A GC-tracked stand-in for a parameter (see test_pe_worker_leak_chain.py for why)."""


class ModuleLike:
    """The slice of torch.nn.Module that holds weights: the two instance dicts, and a child map."""

    def __init__(self, name):
        self.name = name
        self.__dict__["_parameters"] = {}
        self.__dict__["_buffers"] = {}
        self.__dict__["_modules"] = {}


def build_graph():
    """The shape the window measured: model -> lm_head Linear -> _parameters['weight']."""
    model = ModuleLike("model")
    head = ModuleLike("lm_head")
    head.__dict__["_parameters"]["weight"] = TensorLike()
    head.__dict__["_buffers"]["position_ids"] = TensorLike()
    model.__dict__["_modules"]["lm_head"] = head
    model.__dict__["_parameters"]["final"] = TensorLike()
    return model, head


class ReleaseParametersTest(unittest.TestCase):
    def test_it_empties_the_parameter_and_buffer_dicts_of_every_module(self):
        model, head = build_graph()
        release_parameters(model)
        self.assertEqual(head.__dict__["_parameters"], {})
        self.assertEqual(head.__dict__["_buffers"], {})
        self.assertEqual(model.__dict__["_parameters"], {})

    def test_it_returns_how_much_it_emptied_so_the_release_can_log_it(self):
        # "cleared 21 parameters, 3 buffers" is the line that tells the next reader the pop ran; a
        # silent helper cannot be distinguished from one that walked nothing.
        model, _ = build_graph()
        stats = release_parameters(model)
        self.assertEqual(stats["parameters"], 2)          # head's weight and model's final
        self.assertEqual(stats["buffers"], 1)             # head's position_ids, counted as a buffer
        self.assertEqual(stats["modules"], 2)

    def test_the_survivor_really_dies_when_the_entry_is_popped(self):
        # The point of the whole exercise: after the release, the tensor is collectable. Modeled with a
        # weakref, because that is the fact the card reports -- allocated_mib drops only when nothing
        # points at it.
        import weakref

        model, head = build_graph()
        survivor = head.__dict__["_parameters"]["weight"]
        ref = weakref.ref(survivor)
        del survivor
        gc.collect()
        self.assertIsNotNone(ref(), "the graph is not holding the tensor (the test is broken)")
        release_parameters(model)
        gc.collect()
        self.assertIsNone(ref(), "the tensor survives: something still holds it")

    def test_a_module_without_the_dictionaries_is_skipped_not_fatal(self):
        # The graph has plain submodules, and the release runs on a card with a job waiting: it may not
        # raise on the way past one odd module.
        class NoDicts:
            __slots__ = ()

        self.assertEqual(release_parameters(NoDicts()), {"parameters": 0, "buffers": 0, "modules": 1})

    def test_a_graph_that_is_not_a_module_is_ignored(self):
        self.assertEqual(release_parameters(None), {"parameters": 0, "buffers": 0, "modules": 0})


if __name__ == "__main__":
    unittest.main(verbosity=2)
