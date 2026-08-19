from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

output = "sample_rag_document.pdf"
pdf = canvas.Canvas(output, pagesize=letter)
pdf.setTitle("RAG Test Document")
pdf.drawString(72, 740, "RAG Test Document")
pdf.drawString(72, 710, "The Aurora project began in 2024 and uses Python for document processing.")
pdf.drawString(72, 690, "Its retrieval service stores text chunks and returns relevant source passages.")
pdf.drawString(72, 670, "The project owner is Umer Sajid, and the system is designed for research notes.")
pdf.save()
print(output)
