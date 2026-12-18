import json, time, urllib.request
URL="http://127.0.0.1:8888/v1/chat/completions"
M="NemoChonk-Nano-95B-A7B-Preview"

def call(body, timeout=600):
    b={"model":M,"reasoning_effort":"low","temperature":1.0,"top_p":1.0,"min_p":0.005,**body}
    t=time.time()
    r=urllib.request.Request(URL, json.dumps(b).encode(), {"Content-Type":"application/json"})
    d=json.load(urllib.request.urlopen(r, timeout=timeout))
    c=d["choices"][0]; msg=c["message"]
    print(json.dumps({
        "secs": round(time.time()-t,1),
        "finish": c.get("finish_reason"),
        "usage": d.get("usage"),
        "reasoning_chars": len(msg.get("reasoning") or ""),
        "content_chars": len(msg.get("content") or ""),
        "tool_calls": msg.get("tool_calls"),
        "content_head": (msg.get("content") or "")[:300],
        "reasoning_head": (msg.get("reasoning") or "")[:200],
    }, ensure_ascii=False))

print("== tool call")
call({"messages":[{"role":"user","content":"What is the weather in Paris right now? Use the get_weather tool."}],
      "tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],
      "tool_choice":"auto","max_tokens":512})

print("== reasoning terminate")
call({"messages":[{"role":"user","content":"A bat and a ball cost $1.10 total. The bat costs $1.00 more than the ball. Walk through the reasoning carefully."}],
      "max_tokens":1024})

print("== max context admission probe (models)")
r=urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8888/v1/models"), timeout=10)
print(r.read().decode()[:1000])
