import importlib.util
import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_script(name):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RewardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ppo = load_script("train_ppo")
        cls.grpo = load_script("train_grpo")

    def test_ppo_correct_answer_beats_wrong_answer(self):
        self.assertGreater(self.ppo.answer_reward("答案是巴黎", "巴黎"),
                           self.ppo.answer_reward("答案是伦敦", "巴黎"))

    def test_grpo_plain_completions(self):
        scores = self.grpo.correctness_reward(["4", "5"], ["4", "4"])
        self.assertEqual(scores, [1.0, 0.0])

    def test_grpo_conversational_completions(self):
        completions = [[{"role": "assistant", "content": "H2O"}]]
        self.assertEqual(self.grpo.correctness_reward(completions, ["h2o"]), [1.0])

    def test_concise_reward_rejects_empty_and_long(self):
        scores = self.grpo.concise_reward(["", "直接回答", "x" * 41])
        self.assertEqual(scores, [0.0, 0.2, 0.0])


if __name__ == "__main__":
    unittest.main()
