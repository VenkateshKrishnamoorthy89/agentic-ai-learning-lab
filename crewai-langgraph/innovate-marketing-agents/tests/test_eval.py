from app.utils.eval import evaluate_content

def test_evaluate_content_basic():
    content = "# Title\n\n**Meta Description:** A thing.\n\nHello world " + ("word " * 200)
    res = evaluate_content(content, keywords=["hello", "missing"])
    assert 0 <= res.relevance_score <= 1
    assert 0 <= res.quality_score <= 1
