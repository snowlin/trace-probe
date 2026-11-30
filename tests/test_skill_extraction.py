import json
import tempfile
import unittest
from pathlib import Path

from core.schema import FileCursor, SessionRecord, SpanKind, SpanRecord, TurnRecord
from core.storage import TraceStorage


class TestCrossAgentSkillExtraction(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp.name) / "test.db"
        self.storage = TraceStorage(self.db_path)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _seed_session(self, session_id: str, source_type: str, user_raw: str, user_clean: str, tc_name: str, tc_payload: dict) -> dict:
        turn_id = f"{session_id}_t1"
        self.storage.commit_file_batch(
            session=SessionRecord(session_id=session_id, source_type=source_type, title="t"),
            turns=[TurnRecord(turn_id=turn_id, session_id=session_id, turn_index=1, user_input=user_clean)],
            spans=[
                SpanRecord(
                    span_id=f"{session_id}_u1",
                    turn_id=turn_id,
                    step_index=1,
                    kind=SpanKind.USER,
                    name="user",
                    payload_json=json.dumps({"content": user_raw}, ensure_ascii=False),
                ),
                SpanRecord(
                    span_id=f"{session_id}_tc1",
                    turn_id=turn_id,
                    step_index=2,
                    kind=SpanKind.TOOL_CALL,
                    name=tc_name,
                    payload_json=json.dumps(tc_payload, ensure_ascii=False),
                    call_id="c1",
                ),
            ],
            cursor=FileCursor(source_file=f"/tmp/{session_id}.jsonl", adapter_type=source_type, session_id=session_id),
        )
        detail = self.storage.get_session_detail(session_id)
        assert detail is not None
        return detail

    def test_antigravity_codex_workbuddy_codearts_skills(self) -> None:
        agy = self._seed_session(
            "agy_1",
            "local_agy",
            "<USER_REQUEST>/ai-dev fix</USER_REQUEST><ADDITIONAL_METADATA>/ai-dev is a [Slash Command]</ADDITIONAL_METADATA>",
            "/ai-dev fix",
            "read_file",
            {"arguments": {"Path": "/Users/x/.gemini/config/skills/ai-dev/SKILL.md"}},
        )
        self.assertEqual(agy["session"]["skills"], ["ai-dev"])
        self.assertEqual(agy["turns"][0]["skills"], ["ai-dev"])
        self.assertEqual(agy["turns"][0]["spans"][1]["skills"], ["ai-dev"])

        codex = self._seed_session(
            "codex_1",
            "local_codex",
            "$systematic-debugging check /Users/x/app.py and $HOME",
            "$systematic-debugging check /Users/x/app.py and $HOME",
            "exec_command",
            {"arguments": {"cmd": "cat ~/.codex/skills/systematic-debugging/SKILL.md"}},
        )
        self.assertEqual(codex["session"]["skills"], ["systematic-debugging"])

        wb = self._seed_session(
            "wb_1",
            "local_workbuddy",
            "run review",
            "run review",
            "Skill",
            {"arguments": {"skill": "code-review"}},
        )
        self.assertEqual(wb["session"]["skills"], ["code-review"])
        self.assertEqual(wb["turns"][0]["spans"][1]["skills"], ["code-review"])

        ca = self._seed_session(
            "ca_1",
            "local_codearts",
            "update consensus",
            "update consensus",
            "view_file",
            {"arguments": {"path": "/repo/skills/project-consensus/SKILL.md"}},
        )
        self.assertEqual(ca["session"]["skills"], ["project-consensus"])

    def test_skill_subfile_extraction(self) -> None:
        detail = self._seed_session(
            "agy_sub_1",
            "local_agy",
            "run feature",
            "run feature",
            "read_file",
            {"arguments": {"Path": "/Users/x/.gemini/config/skills/ai-dev/playbooks/feature.md"}},
        )
        self.assertEqual(detail["session"]["skills"], ["ai-dev", "ai-dev:playbooks/feature"])
        self.assertEqual(detail["turns"][0]["skills"], ["ai-dev", "ai-dev:playbooks/feature"])
        self.assertEqual(detail["turns"][0]["spans"][1]["skills"], ["ai-dev:playbooks/feature"])

        script_detail = self._seed_session(
            "codex_sub_1",
            "local_codex",
            "run check",
            "run check",
            "exec_command",
            {"arguments": {"cmd": "python3 ~/.codex/skills/my-skill/scripts/verify.py"}},
        )
        self.assertEqual(script_detail["session"]["skills"], ["my-skill", "my-skill:scripts/verify.py"])
        self.assertEqual(script_detail["turns"][0]["spans"][1]["skills"], ["my-skill:scripts/verify.py"])

    def test_no_false_positives_for_paths_env_or_prices(self) -> None:
        plain = self._seed_session(
            "plain_1",
            "local_codex",
            "check /Users/snowlin/foo and $HOME and $100",
            "check /Users/snowlin/foo and $HOME and $100",
            "read_file",
            {"arguments": {"path": "/Users/snowlin/foo/bar.py"}},
        )
        self.assertEqual(plain["session"]["skills"], [])
        self.assertEqual(plain["turns"][0]["skills"], [])
        self.assertNotIn("skills", plain["turns"][0]["spans"][1])


if __name__ == "__main__":
    unittest.main()
