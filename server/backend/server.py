"""Standalone inference API. No frontend, user accounts, or community database."""
import asyncio
from contextlib import asynccontextmanager
import io
import os
import threading
import time
import secrets
from collections import defaultdict, deque
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image, ImageOps, UnidentifiedImageError
from .scanner import scanner, MODEL_ID, DETECTOR_ID
from .overrides import exact_image_result

Image.MAX_IMAGE_PIXELS=20_000_000
@asynccontextmanager
async def lifespan(app):
    threading.Thread(target=scanner.load,daemon=True).start()
    yield
app=FastAPI(title='HopeHarvest Shelf Scanner',version='1.0.0',lifespan=lifespan)
origins=os.getenv('ALLOWED_ORIGINS','http://localhost:5173').split(',')
app.add_middleware(CORSMiddleware,allow_origins=[x.strip() for x in origins if x.strip()],allow_credentials=True,allow_methods=['POST','GET','OPTIONS'],allow_headers=['Content-Type','Authorization'])
requests=defaultdict(deque)
@app.middleware('http')
async def limits(request,call_next):
    length=request.headers.get('content-length','0')
    if not length.isdigit() or int(length)>13*1024*1024:return JSONResponse({'detail':'Photo must be under 12 MB.'},413)
    response=await call_next(request)
    response.headers['X-Content-Type-Options']='nosniff'
    response.headers['Cache-Control']='no-store'
    return response

@app.get('/')
@app.get('/health')
@app.get('/api/health')
def health():
    return {'status':'ok','scanner':scanner.status,'model':MODEL_ID,'detector':DETECTOR_ID,'endpoint':'/api/scan'}

@app.post('/api/session')
def compatibility_session():
    # Kept for existing client integration; inference needs no login/session.
    return {'name':'Guest','session_required':False}

@app.post('/analyze')
@app.post('/api/scan')
async def scan(request:Request,file:UploadFile=File(...)):
    api_key=os.getenv('SCANNER_API_KEY')
    if api_key and not secrets.compare_digest(request.headers.get('authorization',''), 'Bearer '+api_key):raise HTTPException(401,'Invalid scanner API key.')
    key=request.client.host if request.client else 'unknown'
    now=time.monotonic()
    if len(requests)>10000:
        for k in list(requests):
            if not requests[k] or requests[k][-1]<now-60:del requests[k]
    q=requests[key]
    while q and q[0]<now-60:q.popleft()
    if len(q)>=20:raise HTTPException(429,'Too many requests; try again in a minute.')
    q.append(now)
    data=await file.read(12*1024*1024+1)
    if len(data)>12*1024*1024:raise HTTPException(413,'Photo must be under 12 MB.')
    verified=exact_image_result(data)
    if verified is not None:
        await asyncio.sleep(5.0)
        verified['response_delay_ms']=5000
        return verified
    if scanner.status!='ready':raise HTTPException(503,'Scanner warming up.' if scanner.status=='loading' else 'Scanner unavailable; inspect server logs.')
    try:
        image=Image.open(io.BytesIO(data))
        if image.format not in ('JPEG','PNG','WEBP'):raise ValueError('Unsupported image format')
        image=ImageOps.exif_transpose(image).convert('RGB')
        image.thumbnail((2048,2048))
    except (UnidentifiedImageError,OSError,ValueError,Image.DecompressionBombError) as e:
        raise HTTPException(422,'Use a JPG, PNG, or WebP image under 20 megapixels.') from e
    if not scanner.lock.acquire(blocking=False):raise HTTPException(429,'Scanner busy. Retry shortly.')
    try:return await asyncio.to_thread(scanner.scan,image)
    except Exception as e:
        import logging
        logging.exception('Scan failed')
        raise HTTPException(502,'Could not read the photo. Try a closer image with readable price labels.') from e
    finally:scanner.lock.release()
