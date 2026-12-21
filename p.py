import asyncio, json, time, re, requests
H={"User-Agent":"EarlyNewsChecker/2.0 (research probe; contact via github prospectman15/EarlyNewsChecker)"}
CASH=re.compile(r"\$[A-Z]{1,5}\b")
async def bsky(sec=60):
    import websockets
    n=c=0; ex=[]
    async with websockets.connect("wss://jetstream2.us-east.bsky.network/subscribe?wantedCollections=app.bsky.feed.post", max_size=2**22) as ws:
        t=time.time()
        while time.time()-t<sec:
            m=json.loads(await ws.recv()); n+=1
            txt=((m.get("commit") or {}).get("record") or {}).get("text","")
            if CASH.search(txt): c+=1; ex.append(txt[:100].replace("\n"," "))
    print(f"bluesky: {n} events in {sec}s, {c} with cashtags"); [print("   ",e) for e in ex[:4]]
def wiki(sec=30):
    r=requests.get("https://stream.wikimedia.org/v2/stream/recentchange",stream=True,headers=H,timeout=30)
    print("wikimedia status",r.status_code); n=en=0; t=time.time()
    for line in r.iter_lines():
        if line.startswith(b"data:"):
            n+=1; d=json.loads(line[5:]); en+= d.get("wiki")=="enwiki"
        if time.time()-t>sec: break
    print(f"wikimedia: {n} changes in {sec}s, enwiki={en}")
def get(name,url,hdr=H):
    try: r=requests.get(url,headers=hdr,timeout=30); print(name,r.status_code,len(r.text),r.text[:0])
    except Exception as e: print(name,"ERR",e)
asyncio.run(bsky())
wiki()
for n,u in [("prnewswire","https://www.prnewswire.com/rss/news-releases-list.rss"),("globenewswire","https://www.globenewswire.com/RssFeed/orgclass/1/feedTitle/GlobeNewswire%20-%20News%20about%20Public%20Companies"),("businesswire","https://feed.businesswire.com/rss/home/?rss=G1QFDERJXkJeEFtRWA=="),("yahoo rss AMD","https://feeds.finance.yahoo.com/rss/2.0/headline?s=AMD&region=US&lang=en-US"),("gdelt","https://api.gdeltproject.org/api/v2/doc/doc?query=boeing&mode=artlist&format=json&maxrecords=5&timespan=1h"),("sec 8-K atom","https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=8-K&count=40&output=atom"),("sec tickers","https://www.sec.gov/files/company_tickers.json")]:
    get(n,u,{"User-Agent":"EarlyNewsChecker research probe admin@example.invalid"} if "sec.gov" in u else H)
import yfinance as yf, datetime as D
df=yf.Ticker("AMD").history(period="1d",interval="1m"); print("yahoo 1m last bar", df.index[-1] if len(df) else None, "now", D.datetime.utcnow())
df=yf.Ticker("AMD").history(period="60d",interval="5m"); print("yahoo 5m 60d bars", len(df), df.index[0] if len(df) else None)
