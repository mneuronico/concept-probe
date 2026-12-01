"""A probe numbers its layers by the model's blocks: representations whose layer axis is not
blocks 0..k-1 (the embeddings output, or a subset of blocks) would fit a direction on one layer
and read and steer it at another, so they are refused, not misread."""
import numpy as np
import pytest

from concept_probe import ConceptProbe, EvalSet, Target, TargetProbe, read_texts
from fakes import CharChatTok
from tiny_model import TinyCausalLM

POS = ["pp x", "p y p", "ppp z", "xp p", "p z p", "y pp", "pxp", "zpp"]
NEG = [s.replace("p", "n") for s in POS]


@pytest.fixture(scope="module")
def mt():
    return TinyCausalLM(), CharChatTok()


def _read(mt, texts, layers=None):
    m, t = mt
    return read_texts(m, t, texts, layers=layers, cache=False)


def _fit(mt, pos, neg, **kw):
    m, t = mt
    return ConceptProbe.fit(pos, neg, model=m, tokenizer=t, save=False, plots=False, **kw)


@pytest.mark.parametrize("layers", [["embeddings", 0, 1, 2, 3], [1, 2], [0, 2]])
def test_a_probe_refuses_layers_that_are_not_the_first_blocks(mt, layers):
    with pytest.raises(ValueError, match="row l has to be block l"):
        _fit(mt, _read(mt, POS, layers), _read(mt, NEG, layers), layer=1)


def test_the_first_k_blocks_fit_the_same_directions_as_every_block(mt):
    full = _fit(mt, _read(mt, POS), _read(mt, NEG), layer=2)
    first = _fit(mt, _read(mt, POS, [0, 1, 2]), _read(mt, NEG, [0, 1, 2]), layer=2)
    np.testing.assert_allclose(first.directions[2], full.directions[2], rtol=1e-5, atol=1e-6)
    assert first.steer_layer_list() == [2] and first.num_layers == 3


def test_eval_sets_and_neutral_texts_are_checked_too(mt):
    pos, neg = _read(mt, POS), _read(mt, NEG)
    emb = ["embeddings", 0, 1, 2, 3]
    with pytest.raises(ValueError, match="eval set 'eval': these representations hold"):
        _fit(mt, pos, neg, eval_sets=EvalSet("eval", _read(mt, POS, emb), _read(mt, NEG, emb)))
    with pytest.raises(ValueError, match="neutral: these representations hold"):
        _fit(mt, pos, neg, eval_sets=EvalSet("eval", pos, neg), neutral=_read(mt, POS, [1, 2]))
    with pytest.raises(ValueError, match="pos holds the layers"):
        EvalSet("eval", _read(mt, POS, emb), _read(mt, NEG))


def test_bare_arrays_are_taken_as_they_are(mt):
    pos, neg = _read(mt, POS), _read(mt, NEG)
    probe = _fit(mt, pos.data, neg.data, layer=2)
    assert probe.layer == 2


def test_a_target_probe_refuses_them_too(mt):
    labels = ["p"] * len(POS) + ["n"] * len(NEG)
    reps = _read(mt, POS + NEG, ["embeddings", 0, 1, 2, 3])
    with pytest.raises(ValueError, match="row l has to be block l"):
        TargetProbe.fit(reps, Target.categories(labels), layer=1, save=False)
