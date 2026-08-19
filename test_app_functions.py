from app import answer_question, upload_and_process

print("UPLOAD_RESULT")
print(upload_and_process("sample_rag_document.pdf"))
print("ANSWER_RESULT")
print(answer_question("Who is the project owner?"))
