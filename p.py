import requests,time
H={"User-Agent":"EarlyNewsChecker/2.0 (research)"}
for u in ["https://arctic-shift.photon-reddit.com/api/posts/search?subreddit=stocks&after=2026-03-02&before=2026-03-03&limit=100",
          "https://arctic-shift.photon-reddit.com/api/posts/search?subreddit=wallstreetbets&after=2026-03-02&before=2026-03-03&limit=100",
          "https://api.pullpush.io/reddit/search/submission/?subreddit=stocks&after=1772409600&before=1772496000&size=100"]:
    for i in range(3):
        try: r=requests.get(u,headers=H,timeout=60); print(r.status_code, len(r.json().get("data") or []) if r.headers.get("content-type","").startswith("application/json") else r.text[:120].replace("\n"," "), u[8:40])
        except Exception as e: print("ERR",e)
        time.sleep(5)
