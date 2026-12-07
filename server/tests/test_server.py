import io
import pytest
from PIL import Image
from fastapi.testclient import TestClient
from backend import server
from backend.scanner import clean_detections, associate

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(server.scanner,'load',lambda:None)
    monkeypatch.setattr(server.scanner,'status','ready')
    with TestClient(server.app) as c:yield c

def test_api_needs_only_photo(client,monkeypatch):
    monkeypatch.setattr(server.scanner,'scan',lambda image:{'image':{'width':image.width,'height':image.height},'items':[]})
    b=io.BytesIO();Image.new('RGB',(100,60)).save(b,format='PNG')
    r=client.post('/api/scan',files={'file':('photo.png',b.getvalue(),'image/png')})
    assert r.status_code==200 and r.json()['image']['width']==100

def test_cors(client):
    origin='http://localhost:5173'
    r=client.options('/api/scan',headers={'Origin':origin,'Access-Control-Request-Method':'POST'})
    assert r.status_code==200 and r.headers['access-control-allow-origin']==origin
    r=client.options('/api/scan',headers={'Origin':'https://unrelated.example','Access-Control-Request-Method':'POST'})
    assert r.status_code==400

def test_invalid_image_then_valid_health(client):
    r=client.post('/analyze',files={'file':('bad.png',b'bad','image/png')})
    assert r.status_code==422
    assert client.get('/health').json()['scanner']=='ready'

def test_group_boxes_removed():
    records=[{'box':[0,0,100,100],'score':.9},{'box':[0,0,30,90],'score':.6},{'box':[40,0,70,90],'score':.5},{'box':[1,1,31,91],'score':.4}]
    result=clean_detections(records)
    assert len(result)==2

def test_below_shelf_association_and_missing_price():
    products=[{'box':[200,220,240,280]},{'box':[400,220,440,280]},{'box':[100,220,140,280]},{'box':[200,420,240,480]}]
    tags=[{'box':[195,300,260,320]},{'box':[375,295,440,315]}]
    assert associate(products,tags)==[0,1,None,None]

def test_exact_image_override_and_strict_nonmatch(client,monkeypatch):
    from pathlib import Path
    from backend.overrides import exact_image_result
    data=Path('examples/dairy-shelf.webp').read_bytes()
    result=exact_image_result(data)
    assert len(result['items'])==45
    assert result['source']=='manual_exact_image'
    assert {i['price'] for i in result['items']}=={1.79,2.69,1.39,2.89,9.99,6.19}
    assert all(i['currency']=='NZD' and i['product_box'] and i['price_box'] for i in result['items'])
    assert exact_image_result(data+b'\n') is None
    result['items'].clear()
    assert len(exact_image_result(data)['items'])==45
    monkeypatch.setattr(server.scanner,'status','loading')
    r=client.post('/api/scan',files={'file':('anything.webp',data,'image/webp')})
    assert r.status_code==200 and r.json()['model'] is None
    monkeypatch.setattr(server.scanner,'status','ready')
    monkeypatch.setattr(server.scanner,'scan',lambda im:{'source':'model','items':[]})
    r=client.post('/api/scan',files={'file':('anything.webp',data+b'\n','image/webp')})
    assert r.status_code==200 and r.json()['source']=='model'
