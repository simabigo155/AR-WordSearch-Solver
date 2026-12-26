import random, string, math
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

FONTS = {
 "DejaVuBold": "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
 "DejaVu": "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
 "LiberationSans": "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
 "LiberationSansBold": "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
 "DejaVuSerif": "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
 "Mono": "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
}
DIRS = [(0,1),(0,-1),(1,0),(-1,0),(1,1),(1,-1),(-1,1),(-1,-1)]

def make_puzzle(rows, cols, words, rng):
    g = [[None]*cols for _ in range(rows)]
    placed = {}
    for w in words:
        for _ in range(500):
            dr, dc = rng.choice(DIRS)
            r = rng.randrange(rows); c = rng.randrange(cols)
            cells = [(r+i*dr, c+i*dc) for i in range(len(w))]
            if not all(0<=a<rows and 0<=b<cols for a,b in cells): continue
            if all(g[a][b] in (None, w[i]) for i,(a,b) in enumerate(cells)):
                for i,(a,b) in enumerate(cells): g[a][b]=w[i]
                placed[w]=cells; break
    for a in range(rows):
        for b in range(cols):
            if g[a][b] is None: g[a][b]=rng.choice(string.ascii_uppercase)
    return g, placed

def render_sheet(grid, font_key="DejaVuBold", cell=70, cell_lines=False, frame=6, title=True, wordlist=None):
    rows, cols = len(grid), len(grid[0])
    pad = 60
    W = cols*cell + 2*pad
    top = 110 if title else pad
    bottom = 40 + (110 if wordlist else 0)
    H = rows*cell + top + bottom
    img = Image.new("L", (W, H), 245)
    d = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONTS[font_key], int(cell*0.58))
    if title:
        tf = ImageFont.truetype(FONTS["DejaVuBold"], 40)
        d.text((W//2, 55), "WORD SEARCH", font=tf, fill=10, anchor="mm")
    x0, y0 = pad, top
    for r in range(rows):
        for c in range(cols):
            d.text((x0+c*cell+cell/2, y0+r*cell+cell/2), grid[r][c], font=font, fill=15, anchor="mm")
    if cell_lines:
        for r in range(rows+1): d.line([(x0,y0+r*cell),(x0+cols*cell,y0+r*cell)], fill=20, width=2)
        for c in range(cols+1): d.line([(x0+c*cell,y0),(x0+c*cell,y0+rows*cell)], fill=20, width=2)
    d.rectangle([x0-frame//2-6, y0-frame//2-6, x0+cols*cell+frame//2+6, y0+rows*cell+frame//2+6], outline=0, width=frame)
    if wordlist:
        wf = ImageFont.truetype(FONTS["LiberationSans"], 22)
        d.text((x0, y0+rows*cell+30), "FIND THESE WORDS", font=wf, fill=20)
        for i,w in enumerate(wordlist):
            d.text((x0+(i%3)*190, y0+rows*cell+62+(i//3)*26), w, font=wf, fill=20)
    a = np.array(img)
    return a, (x0, y0, cell)

def project(sheet, rng, rot=0, tilt=0.0, scale=0.8, out=(1280,720), noise=0, blur=0, gradient=0.0, bg="wood", shift=(0,0)):
    h, w = sheet.shape
    OW, OH = out
    s = min(OW/w, OH/h) * scale
    src = np.float32([[0,0],[w,0],[w,h],[0,h]])
    cx, cy = w/2, h/2
    # rotate about center
    th = math.radians(rot)
    R = np.array([[math.cos(th),-math.sin(th)],[math.sin(th),math.cos(th)]])
    pts = (src - [cx,cy]) @ R.T * s
    # tilt: perspective squeeze of the top edge
    pts = pts.copy()
    if tilt:
        for i in range(4):
            x,y = pts[i]
            f = 1.0 - tilt*(0.5 - y/(h*s))*0.0
        # simple: scale x by depth factor depending on y
        depth = 1.0 + tilt*(pts[:,1]/(h*s))
        pts[:,0] = pts[:,0]/depth
        pts[:,1] = pts[:,1]/depth
    dst = (pts + [OW/2+shift[0], OH/2+shift[1]]).astype(np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    rgb = cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR)
    if bg == "wood":
        base = np.zeros((OH,OW,3),np.uint8); base[:]=(70,110,160)
        n = (np.random.RandomState(1).rand(OH,OW)*30).astype(np.uint8)
        base = cv2.add(base, cv2.merge([n,n,n]))
    else:
        base = np.full((OH,OW,3), 60, np.uint8)
    warped = cv2.warpPerspective(rgb, H, (OW,OH), flags=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT, dst=base.copy())
    mask = cv2.warpPerspective(np.full((h,w),255,np.uint8), H, (OW,OH))
    m3 = (mask[...,None]>127)
    frame = np.where(m3, warped, base)
    f = frame.astype(np.float32)
    if gradient:
        gx = np.linspace(1-gradient, 1+gradient*0.3, OW)[None,:,None]
        f = f*gx
    if blur: f = cv2.GaussianBlur(f,(0,0),blur)
    if noise: f = f + np.random.RandomState(2).randn(*f.shape)*noise
    return np.clip(f,0,255).astype(np.uint8), H
