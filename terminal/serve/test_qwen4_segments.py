"""Qwen4's segments: the cut character (tools/strata_tokenizer.py SEGMENT_CUT) keeps a token from spanning two segments of a rendered
prompt, as the model's reference encoder tokenizes them apart, and the two functions of serve/frontend.py put it where the segments meet.
A small tokenizer and the template's own text written out here: no model, no GPU.

    python -m unittest serve.test_qwen4_segments
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import strata_tokenizer as ST  # noqa: E402
from serve import frontend as F  # noqa: E402

CUT = ST.SEGMENT_CUT


def tokenizer(pre: str) -> ST.Tokenizer:
    """Bytes, one merged token for two newlines, and the control tokens of a chat turn."""
    tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
    nl = ST.BYTE_TO_UNICODE[10]
    tokens += [nl + nl, "<|im_start|>", "<|im_end|>", "<think>"]
    return ST.Tokenizer(tokens, [nl + " " + nl], [1] * 257 + [3, 3, 4], pre)


class Cut(unittest.TestCase):
    def test_the_cut_ends_a_text_and_adds_no_token(self):
        tok = tokenizer("qwen4")
        self.assertEqual(tok.segment_cut, CUT)
        joined, apart = tok.encode("a\n\nb", parse_special=True), tok.encode("a\n" + CUT + "\nb", parse_special=True)
        self.assertEqual(joined, [97, 256, 98])
        self.assertEqual(apart, [97, 10, 10, 98])
        for parse_special in (False, True):
            self.assertEqual(tok.encode(CUT + "ab" + CUT + CUT + "c" + CUT, parse_special), [97, 98, 99])
        self.assertEqual(tok.encode("x<|im_end|>" + CUT + "\n" + CUT + "\n", parse_special=True), [120, 258, 10, 10])

    def test_resume_points_include_the_cut(self):
        tok = tokenizer("qwen4")
        text = "a" + CUT + "b<|im_end|>c"
        ids, marks = tok.encode_marked(text, parse_special=True)
        self.assertEqual(ids, [97, 98, 258, 99])
        self.assertEqual(marks, [(2, 1), (text.index("c"), 3)])
        for end, n in marks:                       # the encoding of what follows a mark does not depend on what is before it
            self.assertEqual(ids[:n] + tok.encode(text[end:], parse_special=True), ids)

    def test_other_models_do_not_take_the_character(self):
        tok = tokenizer("qwen35")
        self.assertIsNone(tok.segment_cut)
        self.assertEqual(tok.encode("a" + CUT + "b"), [97] + list(CUT.encode("utf-8")) + [98])


class Messages(unittest.TestCase):
    def test_texts_of_system_user_and_tool_messages_are_wrapped(self):
        msgs = [{"role": "system", "content": "S"}, {"role": "developer", "content": "D"},
                {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {"url": "u"}}, "b",
                                             {"type": "text", "text": ""}]},
                {"role": "assistant", "content": "A", "reasoning_content": "R", "tool_calls": [{"function": {"name": "f", "arguments": {"p": "v"}}}]},
                {"role": "tool", "content": ""}, {"role": "tool", "content": "out\n"}, {"role": "user", "content": None}]
        out = F.cut_message_segments(msgs, CUT)
        self.assertEqual(out[0]["content"], CUT + "S" + CUT)
        self.assertEqual(out[1]["content"], CUT + "D" + CUT)
        self.assertEqual(out[2]["content"], [{"type": "text", "text": CUT + "a" + CUT}, {"type": "image_url", "image_url": {"url": "u"}},
                                             CUT + "b" + CUT, {"type": "text", "text": CUT}])
        self.assertIs(out[3], msgs[3])                       # an assistant message: its text is bounded by control tokens
        self.assertEqual(out[4]["content"], CUT)             # no output: "tool\n" and "\n<|im_end|>" are still two segments
        self.assertEqual(out[5]["content"], CUT + "out\n" + CUT)
        self.assertIsNone(out[6]["content"])
        self.assertEqual(msgs[0]["content"], "S")            # the request's messages are not changed
        self.assertEqual(msgs[2]["content"][0]["text"], "a")


HEAD = "<|im_start|>system\nReasoning effort is set to high."
TOOLS_OPEN = ("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
              "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
TOOLS_CLOSE = "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\nexample\n</tool_call>"
REST = "<|im_end|>\n<|im_start|>user\n" + CUT + "hi" + CUT + "<|im_end|>\n<|im_start|>assistant\n<think>"


class Template(unittest.TestCase):
    def test_the_first_system_turn_without_tools(self):
        self.assertEqual(F.cut_template_segments(HEAD + REST, CUT),
                         "<|im_start|>system\n" + CUT + "Reasoning effort is set to high." + CUT + REST)

    def test_each_tool_schema_and_the_newline_after_it(self):
        one, two = '{"type": "function", "function": {"name": "a"}}', '{"type": "function", "function": {"name": "b"}}'
        got = F.cut_template_segments(HEAD + TOOLS_OPEN + one + "\n" + two + "\n" + TOOLS_CLOSE + REST, CUT)
        self.assertEqual(got, "<|im_start|>system\n" + CUT + "Reasoning effort is set to high." + CUT + "\n\n" + CUT + TOOLS_OPEN[2:] + CUT
                         + one + CUT + "\n" + CUT + two + CUT + "\n" + CUT + TOOLS_CLOSE + REST)
        self.assertEqual(got.replace(CUT, ""), HEAD + TOOLS_OPEN + one + "\n" + two + "\n" + TOOLS_CLOSE + REST.replace(CUT, ""))

    def test_another_template_is_left_alone(self):
        for prompt in ("<|im_start|>system\nYou are helpful.<|im_end|>\n", "", "<|im_start|>user\nReasoning effort is set to high."):
            self.assertEqual(F.cut_template_segments(prompt, CUT), prompt)


if __name__ == "__main__":
    unittest.main()
