from aha.agent.core import Agent


def test_agent_search_self(tmp_path):
    p = tmp_path / "a.py"
    p.write_text("print('hello world')\n")
    agent = Agent(str(tmp_path))
    res = agent.search("hello world")
    assert any("hello world" in r.line for r in res)


