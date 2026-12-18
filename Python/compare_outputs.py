"""Compare complete batch and streaming transcripts by exact word edit distance."""
import html
import json
import re
from pathlib import Path

import numpy as np

DIR = Path(__file__).resolve().parents[1] / "data" / "results" / "full_compare"


def align(a, b):
    # Each row first considers deletion and substitution, then propagates
    # insertions from the left using a cumulative minimum.
    vocab = {word: i for i, word in enumerate(set(a + b))}
    target = np.array([vocab[w] for w in b])
    columns = np.arange(len(b) + 1, dtype=np.int32)
    rows = np.empty((len(a) + 1, len(b) + 1), dtype=np.int32)
    rows[0] = columns
    for i, word in enumerate(a, 1):
        row, prev = rows[i], rows[i - 1]
        row[0] = i
        row[1:] = np.minimum(prev[1:] + 1, prev[:-1] + (vocab[word] != target))
        row[:] = columns + np.minimum.accumulate(row - columns)
    i, j = len(a), len(b)
    edits = []
    while i or j:
        if i and j and rows[i,j] == rows[i-1,j-1] + (a[i-1] != b[j-1]):
            i -= 1
            j -= 1
            edits.append(("equal" if a[i] == b[j] else "swap", a[i], b[j]))
        elif i and rows[i,j] == rows[i-1,j] + 1:
            i -= 1
            edits.append(("drop", a[i], ""))
        else:
            j -= 1
            edits.append(("add", "", b[j]))
    edits.reverse()
    assert sum(e[0] != "equal" for e in edits) == rows[-1,-1]
    return edits


def main():
    files = {p.stem: json.loads(p.read_text(encoding="utf8"))
             for p in DIR.glob("*.json") if p.stem in
             {"batch_ctc","batch_rnnt","stream_ctc","stream_rnnt"}}
    times = json.loads((DIR / "times.json").read_text())
    assert len(files) == 4 and set(files) == set(times)
    assert all(abs(x["seconds"]-4711.992)<0.001 for x in files.values())
    report = {"seconds": files["batch_ctc"]["seconds"], "times_s": times, "comparisons": {}}
    page = ['<!doctype html><html lang="ru"><meta charset="utf-8"><title>Сравнение расшифровок</title>',
            '<style>body{font:16px system-ui;max-width:1100px;margin:2em auto;padding:0 1em}table{width:100%;border-collapse:collapse}td,th{padding:.45em;text-align:left;border-bottom:1px solid #ddd;width:50%}mark{background:#ffdf92}</style>',
            '<h1>Полная пресс-конференция · разница текстов</h1><p>Слева пакетный режим, справа streaming 160 мс. Подсвечены различающиеся слова. Знак ∅ обозначает отсутствие слова. Эталонной разметки нет.</p>']
    for model in ("ctc","rnnt"):
        for head in ("raw","e2e"):
            a=files["batch_"+model][head].split()
            b=files["stream_"+model][head].split()
            edits=align(a,b)
            counts={op:sum(e[0]==op for e in edits) for op in ("swap","drop","add")}
            total=sum(counts.values())
            summary=dict(batch_words=len(a),stream_words=len(b),edit_count=total,
                         relative_percent=100*total/len(a),**counts)
            if head == "raw":
                # Locate substitutions/deletions by their batch-word position.
                # Insertions have no corresponding batch word.
                segments = files["batch_"+model]["segments"]
                cuts = np.cumsum([len(s[head].split()) for s in segments])[:-1]
                near_cut = np.zeros(len(a), dtype=bool)
                for cut in cuts:
                    near_cut[max(0, cut-3):cut+3] = True
                changed = np.array([op != "equal" for op,x,_ in edits if x])
                summary["cut_window_3_words_each_side"] = {
                    "words_near": int(near_cut.sum()),
                    "changed_near": int(changed[near_cut].sum()),
                    "words_elsewhere": int((~near_cut).sum()),
                    "changed_elsewhere": int(changed[~near_cut].sum()),
                }
            if head == "e2e":
                def normalized(word):
                    return re.sub(r"[^\w]", "", word.casefold())
                summary["substitutions_only_case_or_punctuation"] = sum(
                    op == "swap" and normalized(x) == normalized(y) for op, x, y in edits
                )
            report["comparisons"][model+"_"+head]=summary
            page.extend([f'<h2>{model.upper()} · {head}</h2><p>{total} правок на {len(a)} слов пакетного результата ({summary["relative_percent"]:.2f}%).</p>',
                         '<table><tr><th>Пакетный</th><th>Streaming</th></tr>'])
            idx=0
            while idx<len(edits):
                if edits[idx][0]=="equal":
                    idx+=1
                    continue
                end=idx+1
                while end<len(edits) and edits[end][0]!="equal":
                    end+=1
                cells=[]
                for k in (1,2):
                    def words(seq):
                        return html.escape(" ".join(e[k] for e in seq if e[k]))
                    left=words(edits[max(0,idx-4):idx])
                    change=words(edits[idx:end]) or "∅"
                    right=words(edits[end:end+4])
                    cells.append(f"<td>{left} <mark>{change}</mark> {right}</td>")
                page.append("<tr>"+"".join(cells)+"</tr>")
                idx=end
            page.append("</table>")
    page.append("</html>")
    (DIR/"diff.html").write_text("\n".join(page),encoding="utf8")
    (DIR/"comparison.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
