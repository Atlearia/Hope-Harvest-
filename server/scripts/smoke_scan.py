"""Real HTTP/GPU smoke test; saves a response and annotated image, never fake results."""
import argparse
import json
import os
import time
from pathlib import Path
import httpx
from PIL import Image, ImageDraw

p=argparse.ArgumentParser()
p.add_argument('--url',default='http://127.0.0.1:8000')
p.add_argument('--image',default='examples/shelf.png')
p.add_argument('--output',default='artifacts/scan')
a=p.parse_args()
Path(a.output).parent.mkdir(parents=True,exist_ok=True)
api_key = os.getenv('SCANNER_API_KEY')
headers = {'Authorization': f'Bearer {api_key}'} if api_key else {}
with httpx.Client(base_url=a.url,timeout=240,headers=headers) as client:
    started=time.perf_counter()
    with open(a.image,'rb') as image:r=client.post('/api/scan',files={'file':(Path(a.image).name,image,'image/webp' if a.image.endswith('.webp') else 'image/png')})
    r.raise_for_status();data=r.json()
    elapsed=round(time.perf_counter()-started,2)
    assert 'items' in data and 'image' in data
    Path(a.output+'.json').write_text(json.dumps(data,indent=2))
    image=Image.open(a.image).convert('RGB');draw=ImageDraw.Draw(image)
    for item in data['items']:
        for key,color in [('product_box','lime'),('price_box','orange')]:
            b=item.get(key)
            if b:
                box=[b[0]*image.width/1000,b[1]*image.height/1000,b[2]*image.width/1000,b[3]*image.height/1000]
                draw.rectangle(box,outline=color,width=2)
                if key=='product_box':draw.text((box[0],box[1]),item['id'].replace('item-',''),fill='black',stroke_width=1,stroke_fill='white')
    image.save(a.output+'.png')
    print(json.dumps({'items':len(data['items']),'latency_seconds':elapsed,'model_ms':data.get('inference_ms'),'output':a.output}))
