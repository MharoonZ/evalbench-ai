"""Human preference review: blinding, independent annotations, disagreement, adjudication, export."""

from __future__ import annotations

import json

import pytest

from eval_engine.human import presentation_order

API = "/api/v1"
RATIONALE = "Response cites the figure from the reference; the other one does not."


@pytest.fixture()
def reviewers(client):
    out = {}
    for name in ("alice", "bob", "carol"):
        r = client.post(f"{API}/users", json={"email": f"{name}@example.com", "display_name": name.title(), "role": "reviewer"})
        assert r.status_code == 201
        out[name] = {"X-EvalBench-User": f"{name}@example.com"}
    return out


@pytest.fixture()
def run(client, project, mock_models, qa_dataset):
    task = client.post(f"{API}/tasks", json={"project_id": project["id"], "name": "qa", "scorers": [{"name": "normalized_exact_match"}]}).json()
    r = client.post(
        f"{API}/runs",
        json={"project_id": project["id"], "task_id": task["id"], "dataset_id": qa_dataset["id"], "model_config_ids": [mock_models["mock-strong"]["id"], mock_models["mock-weak"]["id"]], "seed": 1},
    )
    assert r.json()["status"] == "COMPLETED"
    return r.json()


@pytest.fixture()
def batch(client, run):
    r = client.post(f"{API}/reviews/from-run", json={"run_id": run["id"], "model_a": "mock-strong", "model_b": "mock-weak", "batch": "ab", "selection": "disagreements"})
    assert r.status_code == 201, r.text
    return r.json()


def criteria(winner: str) -> dict:
    return {k: {"winner": winner, "rationale": RATIONALE} for k in ("correctness", "instruction_following")}


def annotate(client, review_id: str, headers: dict, canonical_pref: int | None, outcome: str = "preference"):
    """Submit a judgement expressed in canonical terms, translated to the reviewer's blinded view."""
    a_first = presentation_order(review_id, headers["X-EvalBench-User"])
    displayed = None if canonical_pref is None else (canonical_pref if a_first else 9 - canonical_pref)
    winner = "tie" if canonical_pref is None else ("1" if (canonical_pref <= 4) == a_first else "2")
    body = {"outcome": outcome, "preference": displayed, "criteria": criteria(winner) if outcome == "preference" else {}, "rationale": RATIONALE, "time_spent_s": 12.5}
    return client.post(f"{API}/reviews/{review_id}/annotations", json=body, headers=headers)


def test_reviews_are_created_from_a_run_and_are_blind(client, project, batch, reviewers):
    assert batch["created"] > 3 and batch["data_origin"] == "synthetic"
    again = client.post(f"{API}/reviews/from-run", json={"run_id": client.get(f"{API}/runs").json()["items"][0]["id"], "model_a": "mock-strong", "model_b": "mock-weak", "batch": "ab", "selection": "disagreements"}).json()
    assert again["created"] == 0 and again["skipped_existing"] == batch["created"], "creating the batch twice does not duplicate items"

    items = client.get(f"{API}/reviews?batch=ab&limit=200").json()["items"]
    orders = set()
    for item in items:
        blind = client.get(f"{API}/reviews/{item['id']}/blind", headers=reviewers["alice"])
        body = blind.json()
        text = blind.text
        for needle in ("mock-strong", "mock-weak", "sample_result_id", "model_config"):
            assert needle not in text, f"blind view leaks {needle}: {text[max(0, text.find(needle) - 80) : text.find(needle) + 40]}"
        assert "label" not in body["response_1"] and "label" not in body["response_2"]
        assert body["response_1"]["output_text"] != body["response_2"]["output_text"] and body["is_calibration"] is False
        detail = client.get(f"{API}/reviews/{item['id']}").json()
        orders.add(body["response_1"]["output_text"] == detail["candidate_a"]["output_text"])
        assert body == client.get(f"{API}/reviews/{item['id']}/blind", headers=reviewers["alice"]).json(), "order is stable per reviewer"
    assert orders == {True, False}, "presentation order is randomized across items"
    meta = client.get(f"{API}/reviews/meta").json()
    assert len(meta["scale"]) == 8 and meta["outcomes"] == ["preference", "tie", "insufficient_evidence", "invalid_comparison"]


def test_annotation_validation_and_orientation(client, batch, reviewers, db):
    review_id = client.get(f"{API}/reviews?batch=ab").json()["items"][0]["id"]
    incomplete = client.post(f"{API}/reviews/{review_id}/annotations", json={"outcome": "preference", "preference": 2, "rationale": "too short"}, headers=reviewers["alice"])
    assert incomplete.status_code == 422 and any("rationale" in d for d in incomplete.json()["error"]["details"])
    assert client.post(f"{API}/reviews/{review_id}/annotations", json={"outcome": "tie", "preference": 3, "rationale": RATIONALE}, headers=reviewers["alice"]).status_code == 422
    assert client.post(f"{API}/reviews/{review_id}/annotations", json={"outcome": "preference", "preference": 9, "rationale": RATIONALE}, headers=reviewers["alice"]).status_code == 422

    assert annotate(client, review_id, reviewers["alice"], 2).status_code == 201
    from evalbench_api.models import PreferenceAnnotation

    stored = db.query(PreferenceAnnotation).one()
    assert stored.preference == 2 and stored.criteria["correctness"]["winner"] == "A", "stored in canonical orientation regardless of display order"
    assert stored.a_shown_first == presentation_order(review_id, "alice@example.com") and stored.annotator_type == "human"
    mine = client.get(f"{API}/reviews/{review_id}/blind", headers=reviewers["alice"]).json()["my_annotation"]
    assert mine["preference"] == (2 if stored.a_shown_first else 7)
    assert client.get(f"{API}/reviews/{review_id}/blind", headers=reviewers["bob"]).json()["my_annotation"] is None, "reviews are independent"


def test_agreement_disagreement_history_adjudication_and_export(client, project, batch, reviewers):
    items = [i["id"] for i in client.get(f"{API}/reviews?batch=ab&limit=200").json()["items"]]
    n = len(items)
    # alice and bob agree on everything except the last two items
    for i, rid in enumerate(items):
        assert annotate(client, rid, reviewers["alice"], 2).status_code == 201
        if i == n - 1:
            assert annotate(client, rid, reviewers["bob"], 7).status_code == 201
        elif i == n - 2:
            assert annotate(client, rid, reviewers["bob"], None, outcome="tie").status_code == 201
        else:
            assert annotate(client, rid, reviewers["bob"], 3).status_code == 201

    statuses = {i["id"]: i["status"] for i in client.get(f"{API}/reviews?batch=ab&limit=200").json()["items"]}
    assert list(statuses.values()).count("resolved") == n - 2 and list(statuses.values()).count("needs_adjudication") == 2
    assert client.get(f"{API}/reviews/next?batch=ab", headers=reviewers["alice"]).json()["review_id"] is None
    assert client.get(f"{API}/reviews?batch=ab&pending_for_me=true", headers=reviewers["carol"]).json()["total"] == 2
    batches = client.get(f"{API}/reviews/batches?project_id={project['id']}", headers=reviewers["alice"]).json()
    assert batches[0]["total"] == n and batches[0]["needs_adjudication"] == 2 and batches[0]["annotated_by_me"] == n

    stats = client.get(f"{API}/reviews/stats/agreement?batch=ab").json()
    pair = stats["agreement"]["pairs"][0]
    assert stats["agreement"]["reviewers"] == ["alice@example.com", "bob@example.com"] and pair["n_common"] == n
    assert pair["percent_agreement_direction"] == pytest.approx((n - 2) / n)
    assert pair["cohen_kappa_direction"] is not None and pair["weighted_kappa_ordinal"] is not None
    assert stats["agreement"]["krippendorff_alpha_ordinal"] is not None
    assert stats["position_bias"]["n"] == 2 * n - 1 and stats["status_counts"]["needs_adjudication"] == 2
    assert client.get(f"{API}/reviews/stats/agreement?batch=ab&annotator_type=automated").json()["agreement"]["n_annotations"] == 0

    # bob revises his disagreeing judgement: history is kept
    assert annotate(client, items[-1], reviewers["bob"], 8).json()["revision"] == 2
    detail = client.get(f"{API}/reviews/{items[-1]}").json()
    assert len(detail["annotations"]) == 2 and len(detail["history"]) == 1 and detail["history"][0]["preference"] == 7
    assert detail["consensus"]["status"] == "disagreement" and detail["candidate_a"]["label"] == "mock-strong"

    export = client.get(f"{API}/reviews/export/preferences?batch=ab")
    records = [json.loads(line) for line in export.text.splitlines()]
    assert len(records) == n - 2 and export.headers["x-excluded-unresolved"] == "2" and export.headers["x-records"] == str(n - 2)
    first = records[0]
    assert set(first) == {"prompt", "chosen", "rejected", "preference_strength", "metadata", "provenance"}
    prov = first["provenance"]
    assert prov["chosen_label"] == "mock-strong" and prov["rejected_label"] == "mock-weak" and prov["decided_by"] == "consensus"
    assert prov["annotator_type"] == "human" and prov["data_origin"] == "synthetic" and prov["reviewers"] == ["alice@example.com", "bob@example.com"]
    assert prov["source_type"] == "evaluation_run" and prov["preferences"] == [2, 3] and 0 < first["preference_strength"] <= 1
    assert first["chosen"] != first["rejected"]

    # adjudication resolves the disagreement and wins over the annotations
    short = client.post(f"{API}/reviews/{items[-1]}/adjudicate", json={"outcome": "preference", "preference": 7, "note": "x"})
    assert short.status_code == 422
    assert client.post(f"{API}/reviews/{items[-1]}/adjudicate", json={"outcome": "tie", "preference": 4, "note": "Adjudicator note with evidence."}).status_code == 422
    adj = client.post(f"{API}/reviews/{items[-1]}/adjudicate", json={"outcome": "preference", "preference": 7, "note": "B handles the edge case that A misses."})
    assert adj.status_code == 200 and adj.json()["status"] == "resolved" and adj.json()["adjudicated"] is True
    assert client.post(f"{API}/reviews/{items[-2]}/adjudicate", json={"outcome": "tie", "note": "Both answers are equivalent in content."}).json()["status"] == "resolved"
    assert annotate(client, items[-1], reviewers["carol"], 2).status_code == 409, "adjudicated reviews are closed"

    export = client.get(f"{API}/reviews/export/preferences?batch=ab")
    records = [json.loads(line) for line in export.text.splitlines()]
    assert len(records) == n - 1 and export.headers["x-excluded-no-winner"] == "1", "the adjudicated tie has no winner to export"
    adjudicated = next(r for r in records if r["provenance"]["decided_by"] == "adjudicated")
    assert adjudicated["provenance"]["chosen_label"] == "mock-weak"
    raw = [json.loads(line) for line in client.get(f"{API}/reviews/export/preferences?batch=ab&format=raw").text.splitlines()]
    assert len(raw) == 2 * n and {"reviewer", "preference", "a_shown_first", "rationale", "prompt"} <= set(raw[0])


def test_automated_annotations_are_kept_separate_from_human_ones(client, project, batch, mock_models, reviewers):
    queued = client.post(f"{API}/reviews/auto-annotate", json={"project_id": project["id"], "batch": "ab", "judge_model_config_id": mock_models["mock-judge"]["id"]})
    assert queued.status_code == 202 and queued.json()["annotator_type"] == "automated"
    items = client.get(f"{API}/reviews?batch=ab&limit=200").json()["items"]
    assert all(i["annotation_counts"] == {"human": 0, "automated": 1, "synthetic": 0} for i in items)
    assert all(i["status"] == "open" for i in items), "automated labels never resolve a human review"
    assert client.get(f"{API}/reviews/export/preferences?batch=ab").text == "", "the human export contains no automated labels"
    automated = [json.loads(line) for line in client.get(f"{API}/reviews/export/preferences?batch=ab&annotator_type=automated").text.splitlines()]
    assert automated and all(r["provenance"]["annotator_type"] == "automated" and r["provenance"]["reviewers"] == ["judge:mock-judge"] for r in automated)
    assert sum(r["provenance"]["chosen_label"] == "mock-strong" for r in automated) >= len(automated) * 0.8
    assert client.post(f"{API}/reviews/auto-annotate", json={"project_id": project["id"], "batch": "ghost", "judge_model_config_id": mock_models["mock-judge"]["id"]}).status_code == 404


def test_manual_reviews_calibration_and_roles(client, project, reviewers, monkeypatch):
    body = {
        "project_id": project["id"], "batch": "cal", "task_prompt": "Summarise the memo.", "candidate_a": {"label": "gold-good", "output_text": "Accurate summary."},
        "candidate_b": {"label": "gold-bad", "output_text": "Wrong summary."}, "is_calibration": True, "gold_preference": 2, "required_reviews": 1,
    }  # fmt: skip
    assert client.post(f"{API}/reviews", json={**body, "gold_preference": None}).status_code == 422
    review = client.post(f"{API}/reviews", json=body).json()
    assert review["is_calibration"] is True and review["data_origin"] == "real"
    assert annotate(client, review["id"], reviewers["alice"], 1).json()["review_status"] == "resolved"
    assert annotate(client, review["id"], reviewers["bob"], 6).status_code == 201
    calibration = {c["reviewer"]: c for c in client.get(f"{API}/reviews/stats/agreement?batch=cal").json()["calibration"]}
    assert calibration["alice@example.com"]["direction_accuracy"] == 1.0 and calibration["bob@example.com"]["direction_accuracy"] == 0.0
    assert calibration["bob@example.com"]["mean_absolute_deviation"] == 4.0
    assert client.get(f"{API}/reviews/export/preferences?batch=cal").text == "", "calibration items are excluded from exports by default"
    assert len(client.get(f"{API}/reviews/export/preferences?batch=cal&include_calibration=true").text.splitlines()) in (0, 1)

    # reviewers may annotate but not unblind, adjudicate or export
    from evalbench_api.config import reset_settings

    key = client.post(f"{API}/users", json={"email": "r@example.com", "display_name": "R", "role": "reviewer"}).json()["api_key"]
    monkeypatch.setenv("EVALBENCH_AUTH_MODE", "api_key")
    reset_settings()
    h = {"X-API-Key": key}
    assert client.get(f"{API}/reviews/{review['id']}/blind", headers=h).status_code == 200
    assert client.get(f"{API}/reviews/{review['id']}", headers=h).status_code == 403
    assert client.get(f"{API}/reviews/export/preferences?batch=cal", headers=h).status_code == 403
    assert client.post(f"{API}/reviews/{review['id']}/adjudicate", json={"outcome": "tie", "note": "not allowed for reviewers"}, headers=h).status_code == 403


def test_automated_judge_is_order_checked_and_flipping_judges_produce_no_winner(client, project, batch):
    """Each pair is judged in both orders; a position-biased judge must not be able to pick winners."""
    def judge(name: str, **extra):
        r = client.post(f"{API}/models", json={"project_id": project["id"], "name": name, "provider": "mock", "model_id": "mock-judge", "extra": extra})
        assert r.status_code == 201, r.text
        return r.json()["id"]

    n = batch["created"]
    fair, biased = judge("fair-judge"), judge("first-position-judge", position_bias=5.0)

    client.post(f"{API}/reviews/auto-annotate", json={"project_id": project["id"], "batch": "ab", "judge_model_config_id": fair})
    stats = client.get(f"{API}/reviews/stats/agreement?batch=ab&annotator_type=automated").json()
    assert stats["order_consistency"]["n_comparisons"] == n and stats["order_consistency"]["consistency_rate"] == 1.0
    assert stats["position_bias"]["n"] == 0, "single-order position statistics are not reported for order-checked judgements"
    fair_export = client.get(f"{API}/reviews/export/preferences?batch=ab&annotator_type=automated").text.splitlines()
    assert len(fair_export) > 0

    client.post(f"{API}/reviews/auto-annotate", json={"project_id": project["id"], "batch": "ab", "judge_model_config_id": biased})
    stats = client.get(f"{API}/reviews/stats/agreement?batch=ab&annotator_type=automated").json()
    oc = stats["order_consistency"]
    assert oc["n_comparisons"] == 2 * n and oc["inconsistent"] == n, "the biased judge flipped on every pair"
    assert oc["first_position_pick_rate_when_inconsistent"] == 1.0
    raw = [json.loads(line) for line in client.get(f"{API}/reviews/export/preferences?batch=ab&annotator_type=automated&format=raw").text.splitlines()]
    flipped = [r for r in raw if r["reviewer"] == "judge:first-position-judge"]
    assert len(flipped) == n and all(r["outcome"] == "insufficient_evidence" and r["preference"] is None for r in flipped)
    assert all(r["criteria"]["_order_check"]["consistent"] is False and "Order-inconsistent" in r["rationale"] for r in flipped)
    assert client.get(f"{API}/reviews/stats/agreement?batch=ab").json()["order_consistency"] is None, "human statistics are unaffected"
