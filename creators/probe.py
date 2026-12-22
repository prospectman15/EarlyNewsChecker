import requests, time
H={"User-Agent":"EarlyNewsChecker/2.0 (research scanner)"}
def go(n,u,p=None):
    try:
        r=requests.get(u,params=p,headers=H,timeout=60); t=r.text
        try: k=len(r.json().get("data") or [])
        except Exception: k="-"
        print(n,r.status_code,"rows",k,t[:200].replace("\n"," "),flush=True)
    except Exception as e: print(n,"ERR",str(e)[:150],flush=True)
    time.sleep(3)
A="https://arctic-shift.photon-reddit.com/api/"; P="https://api.pullpush.io/reddit/search/submission/"
go("arctic plain",A+"posts/search",{"subreddit":"wallstreetbets","after":"2021-03-01","before":"2021-03-02","limit":10})
go("arctic flair 1mo",A+"posts/search",{"subreddit":"wallstreetbets","link_flair_text":"DD","after":"2021-03-01","before":"2021-04-01","limit":10})
go("arctic flair 2024",A+"posts/search",{"subreddit":"ValueInvesting","link_flair_text":"Stock Analysis","after":"2024-03-01","before":"2024-04-01","limit":10})
go("arctic small",A+"posts/search",{"subreddit":"ValueInvesting","after":"2024-03-01","before":"2024-03-03","limit":10})
go("pullpush",P,{"subreddit":"wallstreetbets","after":1614556800,"before":1614643200,"size":10})
go("pullpush flair",P,{"subreddit":"wallstreetbets","link_flair_text":"DD","after":1614556800,"before":1617235200,"size":10})
go("pullpush q",P,{"subreddit":"ValueInvesting","q":"analysis","after":1709251200,"before":1711929600,"size":10})
for q in ("wallstreetbets","reddit stocks","finfluencer","stock recommendations youtube","stocktwits","mad money cramer"):
    try:
        for x in requests.get("https://huggingface.co/api/datasets",params={"search":q,"limit":15,"sort":"downloads"},timeout=30).json(): print("HF",q,x["id"],x.get("downloads"))
    except Exception as e: print(e)
