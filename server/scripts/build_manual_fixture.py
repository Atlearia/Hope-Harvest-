"""Manually traced coordinates from the supplied 960x720 WebP; no model output used."""
import hashlib,json
from pathlib import Path
from PIL import Image,ImageDraw
photo=Path('examples/dairy-shelf.webp')
W,H=960,720
norm=lambda b:[round(b[0]/W*1000,2),round(b[1]/H*1000,2),round(b[2]/W*1000,2),round(b[3]/H*1000,2)]
groups=[
 {'name':'Pams Canola Table Spread','price':1.79,'condition':'Club Deal','tag':[59,130,182,205],'boxes':[[0,0,42,67],[37,0,115,35],[105,0,151,28],[145,0,211,43],[204,0,233,52],[38,32,115,81],[109,34,190,86],[185,42,218,91],[212,51,235,94],[0,63,48,132],[45,77,121,132],[117,82,195,134],[189,85,222,135],[219,94,239,135]]},
 {'name':'Pams Canola Table Spread','price':1.79,'condition':'Club Deal','tag':[212,139,326,212],'boxes':[[270,27,351,82],[273,78,350,134]]},
 {'name':'Pams Olive Table Spread','price':2.69,'condition':'Club Deal','tag':[466,135,582,211],'boxes':[[443,0,533,25],[443,19,538,65],[441,57,535,99],[443,94,535,134]]},
 {'name':'Pams Olive Table Spread','price':2.69,'condition':'Club Deal','tag':[648,139,768,210],'boxes':[[627,0,717,34],[716,0,810,33],[623,30,718,72],[715,32,811,75],[621,64,720,102],[714,65,815,105],[619,97,716,135],[712,99,817,138]]},
 {'name':'Value Table Spread','price':1.39,'condition':None,'offer':'Price Rollback','tag':[63,345,177,413],'boxes':[[93,271,165,329],[162,270,235,331]]},
 {'name':'MeadowLea Buttery Spread','price':2.89,'condition':'Club Deal','tag':[864,340,960,411],'boxes':[[796,185,850,222],[849,187,915,230],[818,221,902,259],[815,252,901,294],[812,288,898,328],[903,191,960,235],[902,229,960,268],[900,263,960,300],[897,295,960,329]]},
 {'name':'Mainland Semi-Soft Butter','price':9.99,'condition':'Club Deal','tag':[250,486,305,552],'boxes':[[318,389,386,442],[319,435,383,479]],'note':'The price label hangs below this shelf; it does not refer to the foil-wrapped butter blocks beneath it. Fine-print variant/size on the tag is not fully legible.'},
 {'name':'Lewis Road Creamery Butter','price':6.19,'condition':None,'offer':'Saver','tag':[526,482,579,554],'boxes':[[520,354,600,390],[519,386,598,420],[520,417,597,450],[521,446,596,481]],'note':'Saver label belongs to the white Lewis Road packages on the shelf above, not the yellow butter below.'},
]
items=[]
for g in groups:
 for box in g['boxes']:
  items.append({'id':f'item-{len(items)+1}','name':g['name'],'category':'Dairy & eggs','product_box':norm(box),'price_box':norm(g['tag']),'price':g['price'],'currency':'NZD','currency_inferred':True,'unit':'each','original_price':None,'discount_percent':None,'label_text':f"{g.get('offer',g['condition'] or '')} {g['name']} {g['price']:.2f} ea".strip(),'price_condition':g['condition'],'confidence':None,'detection_confidence':None,'price_match':'manual_label','review_required':bool(g.get('note')),'source':'manual_exact_image','verification_note':g.get('note','Manually traced from the supplied photograph.')})
result={'image':{'width':W,'height':H},'items':items,'source':'manual_exact_image','scope':'discounted_items_only','matched_sha256':hashlib.sha256(photo.read_bytes()).hexdigest(),'notes':'Exact-file override: manually traced visible discounted products only. Prices are the photographed offers, not current store prices. Club Deal conditions apply. NZD inferred from the New Zealand products and labels. No original price or discount percentage is inferred. Partially visible items have boxes around their visible portions; completely hidden units are excluded. Fine print on the Mainland offer is partly unreadable.','model':None,'detector':None,'inference_ms':0,'detection_ms':0}
Path('backend/fixtures/dairy-discounts.json').write_text(json.dumps(result,indent=2)+'\n')
im=Image.open(photo).convert('RGB');draw=ImageDraw.Draw(im)
for g in groups:
 draw.rectangle(g['tag'],outline='#ff8a00',width=3)
 for b in g['boxes']:draw.rectangle(b,outline='#00dc7c',width=2)
Path('artifacts').mkdir(exist_ok=True)
im.save('artifacts/manual-discounts-overlay.png')
print(json.dumps({'items':len(items),'labels':len(groups),'sha256':result['matched_sha256']}))
