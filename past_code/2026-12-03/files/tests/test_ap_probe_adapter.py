from framework.ap_probe_adapter import adapt_decision


def call(**kwargs):
    values = dict(budget=150, round_index=0, last_offer=None, seller_ask=None,
                  probe_rounds=2)
    values.update(kwargs)
    original = {'action': 'OFFER', 'price': 124.5, 'value': 43.59}
    return adapt_decision(original, **values)


def test_only_prespecified_opening_changes():
    assert call()['price'] == 75
    assert call(round_index=1, last_offer=75, seller_ask=112.5)['price'] == 78.95
    assert call(round_index=2)['price'] == 124.5
    assert call(round_index=1, probe_rounds=1)['price'] == 124.5


def test_accept_known_affordable_ask_and_preserve_audit():
    decision = call(seller_ask=70)
    assert decision['action'] == 'ACCEPT' and decision['price'] == 70
    assert decision['value'] is None
    assert decision['original_bpg_decision']['price'] == 124.5


def test_never_exceeds_budget_or_concedes_backwards():
    assert call(last_offer=120)['price'] == 120
    assert call(last_offer=200)['price'] == 150
    assert call(seller_ask=151)['action'] == 'OFFER'
