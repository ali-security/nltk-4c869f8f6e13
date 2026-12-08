"""
Regression tests for GHSA-8mgp-746c-j5xp (CVE-2026-81726): model-artifact APIs
bypassed ``nltk.pathsec`` and read or wrote files outside the allowed NLTK data
roots (CWE-22 / CWE-59 / CWE-73).

``TransitionParser.train`` / ``parse``, ``AveragedPerceptron.save`` / ``load``,
``PerceptronTagger.save_to_json`` / ``load_from_json`` and
``save_maxent_params`` (plus ``Maxent_NE_Chunker.save_params`` and the native
``CRFTagger`` model paths) treated a caller-controlled model path as an
ordinary filename, while ``pathsec.open`` refused the very same path. Each
exploit test below aims one of those APIs at a directory that is OUTSIDE every
allowed root and pairs it with ``pathsec.open`` on the same path as the
negative control; the benign tests confirm in-root model persistence still
works.
"""

import json
import os
import pathlib
import pickle
import shutil
import tempfile
import uuid

import pytest

import nltk.data
from nltk import pathsec

CANARY = "GHSA-8MGP-CANARY"


def _home_dir(prefix):
    """A fresh private directory under ``$HOME``.

    Not a temp dir: on macOS/Windows the per-user temp dir is itself an allowed
    pathsec root, so an attack target staged there would be (correctly)
    permitted and prove nothing; ``$HOME`` is not a root (only ``~/nltk_data``
    is) on every platform.
    """
    return os.path.realpath(
        tempfile.mkdtemp(prefix=prefix, dir=os.path.expanduser("~"))
    )


@pytest.fixture
def sandbox(monkeypatch):
    """Enforce pathsec against one throwaway data root and yield
    ``(root, outside)``: writes inside ``root`` must succeed, any read or write
    under ``outside`` must be refused."""
    root = _home_dir(".nltk_8mgp_root_")
    outside = _home_dir(".nltk_8mgp_outside_")
    monkeypatch.setattr(pathsec, "ENFORCE", True)
    monkeypatch.setattr(nltk.data, "path", [root])
    monkeypatch.setattr(pathsec, "_ALLOWED_ROOTS_CACHE", None)
    monkeypatch.setattr(pathsec, "_LAST_DATA_PATHS", None)
    try:
        resolved = pathlib.Path(outside).resolve()
        if any(
            resolved == r or resolved.is_relative_to(r)
            for r in pathsec._get_allowed_roots()
        ):
            pytest.skip("$HOME is inside an allowed root here; no escape target")
        yield root, outside
    finally:
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(outside, ignore_errors=True)


def _assert_negative_control(path, mode):
    """``pathsec.open`` must refuse the same outside path the API is given."""
    with pytest.raises(PermissionError):
        pathsec.open(path, mode)


def _assert_not_widened(root):
    """A refused model path must not have been added to the sandbox."""
    assert [os.path.realpath(str(p)) for p in nltk.data.path] == [root]


# ==========================================================================
# 1. TransitionParser.train / parse
# ==========================================================================

_GOLD_CONLL = """
Economic  JJ     2      ATT
news  NN     3       SBJ
has       VBD       0       ROOT
little      JJ      5       ATT
effect   NN     3       OBJ
on     IN      5       ATT
financial       JJ       8       ATT
markets    NNS      6       PC
.    .      3       PU
"""


def test_transitionparser_parse_refuses_outside_model(sandbox):
    from nltk.parse.transitionparser import TransitionParser

    root, outside = sandbox
    target = os.path.join(outside, "model.pickle")
    with open(target, "wb") as fh:
        pickle.dump({CANARY: 1}, fh)

    _assert_negative_control(target, "rb")
    with pytest.raises(PermissionError):
        TransitionParser("arc-standard").parse([], target)


def test_transitionparser_train_refuses_outside_model(sandbox):
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from nltk.parse import DependencyGraph
    from nltk.parse.transitionparser import TransitionParser

    root, outside = sandbox
    target = os.path.join(outside, "trained.pickle")

    _assert_negative_control(target, "wb")
    assert not os.path.exists(target)
    with pytest.raises(PermissionError):
        TransitionParser("arc-standard").train(
            [DependencyGraph(_GOLD_CONLL)], target, verbose=False
        )
    assert not os.path.exists(target), "train() wrote a model outside the sandbox"


def test_transitionparser_in_root_train_and_parse_still_work(sandbox):
    pytest.importorskip("numpy")
    pytest.importorskip("scipy")
    pytest.importorskip("sklearn")
    from nltk.parse import DependencyGraph
    from nltk.parse.transitionparser import TransitionParser

    root, outside = sandbox
    model = os.path.join(root, "tp.model")
    gold = DependencyGraph(_GOLD_CONLL)
    parser = TransitionParser("arc-standard")
    parser.train([gold], model, verbose=False)
    assert os.path.isfile(model)
    assert len(parser.parse([gold], model)) == 1


# ==========================================================================
# 2. AveragedPerceptron.save / load
# ==========================================================================


def test_averaged_perceptron_save_refuses_outside_path(sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    root, outside = sandbox
    target = os.path.join(outside, "saved.json")

    _assert_negative_control(target, "w")
    with pytest.raises(PermissionError):
        AveragedPerceptron({CANARY: {"NN": 1.0}}).save(target)
    assert not os.path.exists(target), "save() wrote outside the sandbox"


def test_averaged_perceptron_load_refuses_outside_path(sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    root, outside = sandbox
    target = os.path.join(outside, "weights.json")
    with open(target, "w", encoding="utf-8") as fh:
        json.dump({CANARY: {"NN": 1.0}}, fh)

    _assert_negative_control(target, "r")
    model = AveragedPerceptron()
    with pytest.raises(PermissionError):
        model.load(target)
    assert CANARY not in model.weights, "load() read a model outside the sandbox"


@pytest.mark.skipif(os.name != "posix", reason="symlink planting is a POSIX concern")
def test_averaged_perceptron_save_through_in_root_symlink_is_refused(sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    root, outside = sandbox
    victim = os.path.join(outside, "victim.json")
    with open(victim, "w", encoding="utf-8") as fh:
        fh.write("untouched")
    link = os.path.join(root, "link.json")
    os.symlink(victim, link)

    with pytest.raises(PermissionError):
        AveragedPerceptron({CANARY: {"NN": 1.0}}).save(link)
    with open(victim, encoding="utf-8") as fh:
        assert fh.read() == "untouched", "save() followed a symlink out of the root"


def test_averaged_perceptron_in_root_roundtrip(sandbox):
    from nltk.tag.perceptron import AveragedPerceptron

    root, outside = sandbox
    target = os.path.join(root, "weights.json")
    AveragedPerceptron({"feat": {"NN": 1.0}}).save(target)
    back = AveragedPerceptron()
    back.load(target)
    assert back.weights == {"feat": {"NN": 1.0}}


# ==========================================================================
# 3. PerceptronTagger.save_to_json / load_from_json
# ==========================================================================

LANG = "probe8mgp"


def _tagger():
    from nltk.tag.perceptron import PerceptronTagger

    tagger = PerceptronTagger(load=False)
    tagger.model.weights = {CANARY: {"NN": 1.0}}
    tagger.tagdict = {"the": "DT"}
    tagger.classes = {"NN", "DT"}
    return tagger


def _plant_model(loc, lang=LANG):
    """The attacker's plant: the three json files load_from_json reads."""
    os.makedirs(loc, mode=0o700, exist_ok=True)
    payload = {
        "weights": {CANARY: {"NN": 1.0}},
        "tagdict": {},
        "classes": ["NN"],
    }
    for attr, value in payload.items():
        name = f"averaged_perceptron_tagger_{lang}.{attr}.json"
        with open(os.path.join(loc, name), "w", encoding="utf-8") as fh:
            json.dump(value, fh)


def test_tagger_save_to_json_refuses_outside_loc(sandbox):
    root, outside = sandbox
    loc = os.path.join(outside, "tagger_save")

    _assert_negative_control(os.path.join(loc, "x.json"), "w")
    with pytest.raises(PermissionError):
        _tagger().save_to_json(lang=LANG, loc=loc)
    assert not os.path.exists(loc), "save_to_json() created a dir outside the root"
    _assert_not_widened(root)


def test_tagger_load_from_json_refuses_outside_loc(sandbox):
    from nltk.tag.perceptron import PerceptronTagger

    root, outside = sandbox
    loc = os.path.join(outside, "tagger_load")
    _plant_model(loc)

    tagger = PerceptronTagger(load=False)
    with pytest.raises(PermissionError):
        tagger.load_from_json(lang=LANG, loc=loc)
    assert CANARY not in tagger.model.weights
    _assert_not_widened(root)


def test_tagger_constructor_loc_refuses_outside_loc(sandbox):
    from nltk.tag.perceptron import PerceptronTagger

    root, outside = sandbox
    loc = os.path.join(outside, "tagger_ctor")
    _plant_model(loc)

    with pytest.raises(PermissionError):
        PerceptronTagger(load=True, lang=LANG, loc=loc)
    _assert_not_widened(root)


def test_tagger_lang_traversal_cannot_escape_model_dir(sandbox):
    from nltk.tag.perceptron import PerceptronTagger

    root, outside = sandbox
    loc = os.path.join(root, "model_dir")
    # An existing in-root directory for the '..' walk to start from.
    os.makedirs(os.path.join(loc, "averaged_perceptron_tagger_x"))
    rel = os.path.relpath(outside, os.path.join(loc, "averaged_perceptron_tagger_x"))
    lang = "x" + os.sep + rel + os.sep + "pwn"

    with pytest.raises(ValueError):
        _tagger().save_to_json(lang=lang, loc=loc)
    assert os.listdir(outside) == [], "a path-shaped lang wrote outside the root"

    with pytest.raises(ValueError):
        PerceptronTagger(load=False).load_from_json(lang=lang, loc=loc)


def test_tagger_in_root_save_and_load_roundtrip(sandbox):
    from nltk.data import FileSystemPathPointer
    from nltk.tag.perceptron import PerceptronTagger

    root, outside = sandbox
    loc = os.path.join(root, "model_dir")
    _tagger().save_to_json(lang="eng", loc=loc)
    assert sorted(os.listdir(loc)) == [
        "averaged_perceptron_tagger_eng.classes.json",
        "averaged_perceptron_tagger_eng.tagdict.json",
        "averaged_perceptron_tagger_eng.weights.json",
    ]
    back = PerceptronTagger(load=False)
    back.load_from_json(lang="eng", loc=FileSystemPathPointer(loc))
    assert back.model.weights == {CANARY: {"NN": 1.0}}
    assert back.tagdict == {"the": "DT"}
    _assert_not_widened(root)


def test_tagger_default_save_dir_roundtrip(sandbox):
    """NLTK's own default trained-model dir keeps working: train/save with no
    ``loc`` and read it back from ``save_dir``."""
    from nltk.data import FileSystemPathPointer
    from nltk.tag.perceptron import PerceptronTagger

    lang = "t8mgp" + uuid.uuid4().hex[:8]
    tagger = PerceptronTagger(load=False, lang=lang)
    try:
        tagger.train(
            [[("today", "NN"), ("is", "VBZ"), ("good", "JJ"), ("day", "NN")]],
            save_loc=tagger.save_dir,
        )
        assert os.path.isdir(tagger.save_dir)
        back = PerceptronTagger(lang=lang, loc=FileSystemPathPointer(tagger.save_dir))
        assert back.classes == tagger.classes
    finally:
        shutil.rmtree(tagger.save_dir, ignore_errors=True)


# ==========================================================================
# 4. save_maxent_params / Maxent_NE_Chunker.save_params
# ==========================================================================


def _maxent_params():
    numpy = pytest.importorskip("numpy")
    wgt = numpy.array([0.5, -0.5, 0.25, 0.125])
    mpg = {("f", "v", "A"): 0, ("f", "v", "B"): 1}
    lab = ["A", "B"]
    aon = {"A": 2, "B": 3}
    return wgt, mpg, lab, aon


def test_save_maxent_params_refuses_outside_dir(sandbox):
    from nltk.classify.maxent import save_maxent_params

    wgt, mpg, lab, aon = _maxent_params()
    root, outside = sandbox
    tab_dir = os.path.join(outside, "maxent_out")

    _assert_negative_control(os.path.join(tab_dir, "weights.txt"), "w")
    with pytest.raises(PermissionError):
        save_maxent_params(wgt, mpg, lab, aon, tab_dir=tab_dir)
    assert not os.path.exists(tab_dir), "save_maxent_params wrote outside the root"


def test_save_maxent_params_in_root_roundtrip(sandbox):
    import numpy

    from nltk.classify.maxent import load_maxent_params, save_maxent_params
    from nltk.data import FileSystemPathPointer

    wgt, mpg, lab, aon = _maxent_params()
    root, outside = sandbox
    tab_dir = os.path.join(root, "maxent")
    assert save_maxent_params(wgt, mpg, lab, aon, tab_dir=tab_dir) == tab_dir

    wgt2, mpg2, lab2, aon2 = load_maxent_params(FileSystemPathPointer(tab_dir))
    assert numpy.allclose(wgt2, wgt)
    assert mpg2 == mpg
    assert lab2 == lab
    assert aon2 == aon


def test_save_maxent_params_default_dir_is_private(sandbox):
    from nltk.classify.maxent import save_maxent_params

    wgt, mpg, lab, aon = _maxent_params()
    tab_dir = save_maxent_params(wgt, mpg, lab, aon)
    try:
        # Not the old shared, guessable /tmp: a fresh directory of its own.
        assert os.path.realpath(tab_dir) != os.path.realpath(tempfile.gettempdir())
        assert sorted(os.listdir(tab_dir)) == [
            "alwayson.tab",
            "labels.txt",
            "mapping.tab",
            "weights.txt",
        ]
        if os.name == "posix":
            assert (os.stat(tab_dir).st_mode & 0o077) == 0
    finally:
        shutil.rmtree(tab_dir, ignore_errors=True)


def _ne_chunker():
    from nltk.chunk.named_entity import Maxent_NE_Chunker, NEChunkParserTagger
    from nltk.classify.maxent import BinaryMaxentFeatureEncoding, MaxentClassifier

    wgt, mpg, lab, aon = _maxent_params()
    encoding = BinaryMaxentFeatureEncoding(lab, mpg, alwayson_features=True)
    chunker = Maxent_NE_Chunker.__new__(Maxent_NE_Chunker)
    chunker._fmt = "binary"
    chunker._tagger = NEChunkParserTagger(classifier=MaxentClassifier(encoding, wgt))
    return chunker


def test_ne_chunker_save_params_refuses_outside_dir(sandbox):
    root, outside = sandbox
    chunker = _ne_chunker()
    tab_dir = os.path.join(outside, "ne_params")
    with pytest.raises(PermissionError):
        chunker.save_params(tab_dir=tab_dir)
    assert not os.path.exists(tab_dir)


def test_ne_chunker_save_params_default_is_private(sandbox):
    tab_dir = _ne_chunker().save_params()
    try:
        assert not tab_dir.rstrip("/\\").endswith("english_ace_binary")
        assert "weights.txt" in os.listdir(tab_dir)
    finally:
        shutil.rmtree(tab_dir, ignore_errors=True)


# ==========================================================================
# 5. CRFTagger: model paths handed to the native pycrfsuite reader/writer
# ==========================================================================

_CRF_TRAIN = [
    [("the", "DT"), ("dog", "NN")],
    [("a", "DT"), ("cat", "NN")],
]


def test_crf_train_refuses_outside_model(sandbox):
    pytest.importorskip("pycrfsuite")
    from nltk.tag.crf import CRFTagger

    root, outside = sandbox
    target = os.path.join(outside, "model.crf")
    with pytest.raises(PermissionError):
        CRFTagger().train(_CRF_TRAIN, target)
    assert not os.path.exists(target), "CRFTagger.train wrote outside the root"


def test_crf_set_model_file_refuses_outside_model(sandbox):
    pytest.importorskip("pycrfsuite")
    from nltk.tag.crf import CRFTagger

    root, outside = sandbox
    # A genuine model trained inside the root, then copied outside it.
    inside = os.path.join(root, "model.crf")
    CRFTagger().train(_CRF_TRAIN, inside)
    target = os.path.join(outside, "model.crf")
    shutil.copyfile(inside, target)

    _assert_negative_control(target, "rb")
    with pytest.raises(PermissionError):
        CRFTagger().set_model_file(target)
    # The in-root model still loads.
    CRFTagger().set_model_file(inside)


# ==========================================================================
# 6. The generic loader underneath the model APIs stays sandboxed
# ==========================================================================


@pytest.mark.skipif(
    os.name != "posix", reason="file: URL path resolution is POSIX-specific here"
)
def test_data_load_file_url_refuses_outside_file(sandbox):
    root, outside = sandbox
    target = os.path.join(outside, "resource.txt")
    with open(target, "w", encoding="utf-8") as fh:
        fh.write(CANARY)
    with pytest.raises((PermissionError, ValueError)):
        nltk.data.load(pathlib.Path(target).as_uri(), format="raw", cache=False)
