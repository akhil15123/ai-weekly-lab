import pytest

from paperclip_crew import PaperclipClient, RunContext, TemplateLLM
from paperclip_crew.agent import report_usage
from paperclip_crew.fake import FakePaperclip
from paperclip_crew.llm import Usage, estimate_tokens
from paperclip_crew.simulate import run_crew


def test_every_heartbeat_that_calls_the_model_reports_usage():
    issue, _, log, fake = run_crew("Explain vector search", TemplateLLM())
    assert issue["status"] == "done"
    assert len(fake.cost_events) == len(log) == 3
    ev = fake.cost_events[0]
    assert ev["agentId"] == "a-res" and ev["companyId"] == "co-1"
    assert ev["inputTokens"] > 0 and ev["outputTokens"] > 0
    assert ev["costCents"] == 0 and ev["billingType"] == "fixed"
    assert ev["occurredAt"].endswith("+00:00")


class FixedUsageLLM(TemplateLLM):
    def complete(self, system, user):
        out = super().complete(system, user)
        self.last_usage = Usage("acme", "big-model", 1_000_000, 200_000)
        return out


def test_cost_is_priced_from_env_rates():
    fake = FakePaperclip({"a": "researcher"})
    url = fake.serve()
    try:
        llm = FixedUsageLLM()
        llm.complete("ROLE: writer", "Task: x")
        ctx = RunContext(url, "k", "a", "t", company_id="co", price_in_cents_per_mtok=300,
                         price_out_cents_per_mtok=1500)
        report_usage(ctx, PaperclipClient(url, "k"), llm)
        ev = fake.cost_events[0]
        assert ev["costCents"] == 300 + 300  # 1M in @300c + 0.2M out @1500c
        assert ev["billingType"] == "metered_api"
        assert (ev["provider"], ev["model"]) == ("acme", "big-model")
    finally:
        fake.close()


def test_report_failure_does_not_raise(capsys):
    class Broken:
        def report_cost(self, *a, **k):
            raise RuntimeError("down")

    llm = TemplateLLM()
    llm.complete("ROLE: writer", "Task: x")
    ctx = RunContext("http://x", "k", "a", "t", company_id="co")
    assert report_usage(ctx, Broken(), llm) is None
    assert "cost report failed" in capsys.readouterr().err


def test_no_company_or_no_usage_skips_reporting():
    llm = TemplateLLM()
    assert report_usage(RunContext("http://x", "k", "a", "t"), None, llm) is None
    llm.complete("ROLE: writer", "Task: x")
    assert report_usage(RunContext("http://x", "k", "a", "t"), None, llm) is None


@pytest.mark.parametrize("text,n", [("", 0), ("abcd", 1), ("abcde", 2), ("x" * 400, 100)])
def test_estimate_tokens(text, n):
    assert estimate_tokens(text) == n


def test_context_reads_prices_from_env():
    ctx = RunContext.from_env({"PAPERCLIP_AGENT_ID": "a", "PAPERCLIP_COMPANY_ID": "co",
                               "CREW_PRICE_IN_CENTS_PER_MTOK": "250", "CREW_PRICE_OUT_CENTS_PER_MTOK": "1000"})
    assert (ctx.company_id, ctx.price_in_cents_per_mtok, ctx.price_out_cents_per_mtok) == ("co", 250.0, 1000.0)
