import pdfplumber
import json
import re

def extract_chapters_from_pdf(pdf_path):
    chapters = []
    current_chapter = None

    with pdfplumber.open("C:\Users\Downloads\DesignPatterns.pdf") as pdf:
        for i in range(len(pdf.pages)):
            page = pdf.pages[i]
            text = page.extract_text()

            if text:
                # Split the text into lines
                lines = text.split('\n')

                for line in lines:
                    # Check if the line matches a chapter title pattern
                    chapter_match = re.match(r'^(Chapter \d+: .+)', line)
                    if chapter_match:
                        # If we have a current chapter, save it before starting a new one
                        if current_chapter:
                            chapters.append(current_chapter)

                        # Start a new chapter
                        current_chapter = {
                            "title": chapter_match.group(1),
                            "content": "",
                            "keywords": []  # You can add keywords later if needed
                        }
                    elif current_chapter:
                        # Append the line to the current chapter's content
                        current_chapter["content"] += line + "\n"

        # Don't forget to add the last chapter if it exists
        if current_chapter:
            chapters.append(current_chapter)

    return chapters

def save_chapters_to_json(chapters, output_path):
    with open(output_path, 'w', encoding='utf-8') as json_file:
        json.dump(chapters, json_file, ensure_ascii=False, indent=4)

# Usage
pdf_path = "DesignPatterns.pdf"  # Replace with your PDF file path
output_json_path = "chapters.json"  # Output JSON file path

chapters = extract_chapters_from_pdf(pdf_path)
save_chapters_to_json(chapters, output_json_path)

print(f"Extracted {len(chapters)} chapters and saved to {output_json_path}.")