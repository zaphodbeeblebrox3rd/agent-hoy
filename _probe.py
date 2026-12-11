import sys, time, json
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from browser_bridge import list_pages, _pooled_session, run_actions, read_page

ws = ""
for t in list_pages(9222):
    if "ezto.mheducation.com" in str(t.get("url")):
        ws = t["webSocketDebuggerUrl"]
s = _pooled_session(ws)

print(run_actions(ws, [("click", "Return to question")]))
time.sleep(1.5)


def dump():
    expr = """
(() => {
  const out = [];
  document.querySelectorAll('select').forEach((x, i) => {
    // row label = first non-empty text among LI's own children
    const li = x.closest('li');
    const lab = li ? (li.querySelector('.option-container')?.innerText || li.innerText).replace(/\\s+/g,' ').trim().slice(0,30) : '';
    out.push(i + ' val=' + x.value + ' lab=' + lab);
  });
  return JSON.stringify(out);
})()
"""
    r = s.call("Runtime.evaluate", {"expression": expr, "returnByValue": True})
    return (r.get("result") or {}).get("value")


print("selects:", dump())
print(run_actions(ws, [("choose", "Co | 2")]))
time.sleep(0.7)
print("selects:", dump())
