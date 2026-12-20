import json
from pathlib import Path

from govgraph.ingest.parse_ai_act import parse_ai_act
from govgraph.ingest.run_extraction import load_json, run
from govgraph.llm import FakeLLMClient

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "eu_ai_act_2024_1689_en.html"


def test_run_writes_json_that_roundtrips(tmp_path: Path) -> None:
    doc = parse_ai_act(RAW)
    art8 = next(a for a in doc.articles if a.number == 8)
    quote = next(line.strip() for line in art8.text.split("\n") if "shall comply" in line)
    response = json.dumps(
        {
            "obligations": [
                {
                    "text": quote,
                    "modality": "MUST",
                    "subject_role": "provider",
                    "condition": None,
                    "concepts": ["compliance"],
                }
            ]
        }
    )
    out = tmp_path / "nested" / "obligations.json"
    llm = FakeLLMClient(fixed_response=response, model_id="test-model")

    rows = run(llm, doc, output=out)
    assert out.exists()
    assert len(rows) > 0
    assert rows[0]["model_id"] == "test-model"

    reloaded = load_json(out)
    assert [r.model_dump() for r in reloaded] == rows
