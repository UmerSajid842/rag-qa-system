import gradio as gr
from rag_pipeline import RAGQASystem

# Initialize RAG system
rag = RAGQASystem()

# 🔹 Upload Function
def upload_and_process(files):
    try:
        if not files:
            return "❌ No file uploaded"

        # Ensure list
        file_list = files if isinstance(files, list) else [files]
        total_chunks = 0

        for file in file_list:
            # Handle Gradio file input
            file_path = file.name if hasattr(file, "name") else file

            print(f"Processing: {file_path}")
            chunks = rag.vector_store.add_pdf(file_path)
            total_chunks += chunks

        msg = f"✅ Uploaded {len(file_list)} file(s)"
        msg += f" | {total_chunks} chunks indexed"
        return msg

    except (ValueError, FileNotFoundError, IOError) as e:
        print("ERROR:", str(e))
        return f"❌ Error: {str(e)}"


def answer_question(question):
    try:
        if not question.strip():
            return "❌ Please enter a question", ""

        result = rag.query(question)

        # Ensure answer is a string
        answer = str(result.get("answer", "")).strip()

        # Format answer with summary from top sources
        answer_text = f"### ✅ Answer:\n{answer}\n\n"
        answer_text += "### 📄 Sources Summary:\n"

        # Take the top two or three sources for a brief summary
        for i, doc in enumerate(result["sources"][:3], 1):
            if isinstance(doc, dict):
                text = doc.get("text", "")
            else:
                text = doc.page_content

            answer_text += f"{i}. {text[:300]}...\n\n"  # Give a slightly longer preview

        return answer_text, answer

    except (ValueError, KeyError, AttributeError) as e:
        print("ERROR:", str(e))
        return f"❌ Error: {str(e)}", ""


# 🔹 UI
with gr.Blocks(title="RAG Q&A System") as demo:
    gr.Markdown("# 📚 RAG-Based Question Answering System")
    gr.Markdown("Upload PDFs and ask questions about them!")

    with gr.Row():

        # LEFT SIDE → Upload
        with gr.Column():
            gr.Markdown("### 📤 Upload PDFs")

            file_input = gr.File(
                label="Upload PDF",
                file_count="multiple",
                file_types=[".pdf"]
            )

            upload_btn = gr.Button("Upload & Index")
            upload_status = gr.Textbox(label="Status")

            upload_btn.click(
                fn=upload_and_process,
                inputs=[file_input],
                outputs=[upload_status]
            )

        # RIGHT SIDE → Q&A
        with gr.Column():
            gr.Markdown("### ❓ Ask Question")

            question_input = gr.Textbox(
                label="Your Question",
                placeholder="What is machine learning?",
                lines=3
            )

            submit_btn = gr.Button("Get Answer")

            answer_output = gr.Markdown()
            answer_raw = gr.Textbox(visible=False)

            submit_btn.click(
                fn=answer_question,
                inputs=[question_input],
                outputs=[answer_output, answer_raw]
            )

    gr.Markdown("---")
    gr.Markdown("💡 Upload PDFs → Ask Questions → Get Answers")


# 🔹 Run App
if __name__ == "__main__":
    demo.launch(share=False)