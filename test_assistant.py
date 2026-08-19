from assistant_core import AssistantStore, PersonalAssistant


def test_assistant_query_and_audit(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_OPENAI", "0")
    from langchain_core.documents import Document
    from rag_pipeline import RAGQASystem

    rag = RAGQASystem(str(tmp_path / "storage"))
    rag.vector_store.vectorstore.add_documents([
        Document(page_content="Umer built a RAG document assistant for his portfolio.", metadata={"source": "portfolio.md", "page": 1}),
    ])
    store = AssistantStore(str(tmp_path / "assistant.sqlite3"))
    assistant = PersonalAssistant(rag, store)
    result = assistant.query("What did Umer build?")
    assert result["conversation_id"]
    assert result["sources"]
    assert store.recent_audit(10)


def test_approval_required_for_actions(tmp_path):
    store = AssistantStore(str(tmp_path / "assistant.sqlite3"))
    from rag_pipeline import RAGQASystem
    assistant = PersonalAssistant(RAGQASystem(str(tmp_path / "storage")), store)
    request = assistant.plan_action("delete_file", {"path": "project.txt"}, "User requested cleanup")
    assert request["status"] == "pending"
    assert "No action has been executed" in request["message"]
    cancelled = assistant.cancel_action(request["approval_id"])
    assert cancelled["status"] == "cancelled"


def test_workspace_requires_approval(tmp_path):
    from workspace import WorkspaceManager

    project = tmp_path / "project"
    project.mkdir()
    (project / "README.md").write_text("Umer built a personal RAG assistant.", encoding="utf-8")
    manager = WorkspaceManager(str(tmp_path / "workspaces.json"))
    try:
        list(manager.iter_files(str(project)))
        assert False, "unapproved workspace should not be readable"
    except PermissionError:
        pass
    manager.add_root(str(project), "Test project")
    documents = manager.to_documents(str(project))
    assert len(documents) == 1
    assert documents[0].metadata["source"].startswith("workspace:")
