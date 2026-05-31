import pdfplumber
import os

class PDFloader:
    def __init__(self, folder_path):
        self.folder_path=folder_path

    def load_pdfs(self):
        docs=[]

        for file in os.listdir(self.folder_path):
            if file.endswith(".pdf"):
                path=os.path.join(self.folder_path, file)
                text=self.extract_text(path)
                docs.append({
                    "file_name": file,
                    "text": text
                })
        return docs
    
    def extract_text(self, path):
        text = ""
        with pdfplumber.open(path) as pdf:
            for page in pdf.pages:
                page_text=page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text