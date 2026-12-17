from retrain.registry import decide_promotion


def scores(overall, **stores):
    return {"rmsle": overall, **{f"rmsle_store_{k[1:]}": v for k, v in stores.items()}}


def test_first_model_is_promoted():
    assert decide_promotion(scores(0.30), None, 0.01, 0.10)[0]


def test_small_improvement_is_not_enough():
    ok, reason = decide_promotion(scores(0.298, s1=0.3), scores(0.300, s1=0.3), 0.01, 0.10)
    assert not ok and "not better" in reason


def test_clear_improvement_is_promoted():
    assert decide_promotion(scores(0.28, s1=0.28, s2=0.28), scores(0.30, s1=0.30, s2=0.30), 0.01, 0.10)[0]


def test_store_guardrail_blocks_hidden_regression():
    ok, reason = decide_promotion(scores(0.27, s1=0.20, s2=0.40), scores(0.30, s1=0.30, s2=0.30), 0.01, 0.10)
    assert not ok and "rmsle_store_2" in reason
