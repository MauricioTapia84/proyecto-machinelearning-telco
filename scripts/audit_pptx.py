"""Extract slide text and tables from the EP3 presentation."""

from pptx import Presentation

PPTX = r'C:\Users\admin\Downloads\Predicción de Fuga de Clientes Selección y Evaluación del Modelo.pptx'
OUTPUT = r'C:\Users\admin\Documents\GitHub\proyecto-machinelearning-telco\docs\PPTX_revision.txt'

prs = Presentation(PPTX)
out = [f'SLIDES={len(prs.slides)}']

for slide_number, slide in enumerate(prs.slides, 1):
    out.append(f'===== SLIDE {slide_number} =====')
    shape_names = []
    for shape in slide.shapes:
        shape_names.append(shape.name)
        if getattr(shape, 'has_text_frame', False):
            text = '\n'.join(
                paragraph.text
                for paragraph in shape.text_frame.paragraphs
                if paragraph.text.strip()
            )
            if text.strip():
                out.append(text)
        if getattr(shape, 'has_table', False):
            for row in shape.table.rows:
                out.append(' | '.join(cell.text for cell in row.cells))
        if getattr(shape, 'shape_type', None) == 13:
            out.append('[IMAGE]')
    out.append('SHAPES=' + ', '.join(shape_names))

text = '\n\n'.join(out)
with open(OUTPUT, 'w', encoding='utf-8') as output_file:
    output_file.write(text)

print(text)
