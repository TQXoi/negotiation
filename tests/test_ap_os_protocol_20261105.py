import unittest
from framework.ap_os_protocol_20261105 import compact_prompt, CompactModel
from framework.ap_os_protocol_20261103 import ACTION_SCHEMA, EVALUATION_MARKER


class ProtocolContract(unittest.TestCase):
    def test_candidate_keeps_constraints(self):
        p = 'budget=150; no agreement above budget. ' + ACTION_SCHEMA + 'deadline=20'
        q = compact_prompt(p)
        self.assertIn('budget=150; no agreement above budget.', q)
        self.assertIn('deadline=20', q)
        self.assertIn('at most 20 words', q)
        self.assertNotIn('OUTPUT CONTRACT FOR THIS EVALUATION', q)

    def test_evaluation_is_not_candidate_schema(self):
        q = compact_prompt(ACTION_SCHEMA + EVALUATION_MARKER + ' LOCKED=100')
        self.assertIn('LOCKED=100', q)
        self.assertIn('trajectory', q)
        self.assertNotIn('brief private rationale', q)

    def test_no_decode_changes_or_silent_response_repair(self):
        class Fake:
            def generate(self, prompt, **kwargs):
                self.kwargs = kwargs
                return '{"price":150,"strategy":"unfinished'
        model = Fake()
        raw = CompactModel(model, None).generate(ACTION_SCHEMA, temperature=.7, max_tokens=1024)
        self.assertEqual(model.kwargs, dict(temperature=.7, max_tokens=1024))
        self.assertEqual(raw, '{"price":150,"strategy":"unfinished')


if __name__ == '__main__': unittest.main()
