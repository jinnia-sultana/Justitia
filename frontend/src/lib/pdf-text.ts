import type { PDFPageProxy } from "pdfjs-dist";

interface PageText {
  page_number: number;
  text: string;
  word_boxes: { text: string; bbox: number[] }[];
}

const MAX_BYTES = 30 * 1024 * 1024; // the server accepts 32 MB of page text

/**
 * The text layer of a PDF as JSON, read in the browser (FR-25). Pages without text are left
 * out: the server recognises those. Null when nothing could be read; the server then tries.
 */
export async function readPdfText(file: File): Promise<string | null> {
  const pdfjs = await import("pdfjs-dist");
  pdfjs.GlobalWorkerOptions.workerPort ??= new Worker(new URL("pdfjs-dist/build/pdf.worker.min.mjs", import.meta.url), { type: "module" });
  const task = pdfjs.getDocument({ data: new Uint8Array(await file.arrayBuffer()) });
  try {
    const pdf = await task.promise;
    const pages: PageText[] = [];
    for (let number = 1; number <= pdf.numPages; number++) {
      const page = await readPage(await pdf.getPage(number), number);
      if (page.text.trim()) pages.push(page);
    }
    const json = JSON.stringify(pages);
    return pages.length && new Blob([json]).size <= MAX_BYTES ? json : null;
  } catch {
    return null; // damaged, locked or unusual: the server gives the reason
  } finally {
    await task.destroy();
  }
}

async function readPage(page: PDFPageProxy, page_number: number): Promise<PageText> {
  const view = page.getViewport({ scale: 1 });
  const { items } = await page.getTextContent();
  let text = "";
  const word_boxes: PageText["word_boxes"] = [];
  for (const item of items) {
    if (!("str" in item)) continue;
    text += item.str + (item.hasEOL ? "\n" : "");
    if (!item.str.trim()) continue;
    // Two opposite corners of the run, along the direction in which it is written.
    const [a, b, c, d, x, y] = item.transform as number[];
    const along = item.width / (Math.hypot(a, b) || 1);
    const up = item.height / (Math.hypot(c, d) || 1);
    const [x0, y0] = view.convertToViewportPoint(x, y);
    const [x1, y1] = view.convertToViewportPoint(x + a * along + c * up, y + b * along + d * up);
    const share = (value: number, whole: number) => Math.round(Math.min(1, Math.max(0, value / whole)) * 1e5) / 1e5;
    word_boxes.push({
      text: item.str.slice(0, 1000),
      bbox: [
        share(Math.min(x0, x1), view.width), share(Math.min(y0, y1), view.height),
        share(Math.max(x0, x1), view.width), share(Math.max(y0, y1), view.height),
      ],
    });
  }
  page.cleanup();
  return { page_number, text, word_boxes };
}
