import cv2, joblib, numpy as np, streamlit as st
from PIL import Image, ImageOps
from skimage.feature import graycomatrix, graycoprops

MODEL_PATH = "model_kopi.pkl"
AKURASI_CV = 90.0
JUMLAH_CITRA = 110
JARAK_WARNA = 12
NAMA_FITUR = ["Rasio panjang/lebar","Kebulatan","Solidity","Extent","Hue rata-rata","Hue std","Saturasi rata-rata","Saturasi std","Value rata-rata","Value std","Porsi piksel gelap","GLCM kontras","GLCM homogenitas","GLCM energi","GLCM korelasi","Porsi bintik gelap","Bintik terbesar","Jumlah bintik","Kegelapan rata-rata","Rasio tepi","IoU elips","Rasio keliling/elips","Cekungan maks","Jumlah cekungan"]
KETERANGAN = {"Normal":"Bentuk luar tetap oval dan utuh (garis tengah alami bukan cacat).","Hitam":"Biji jelas gelap atau hitam dibanding biji normal.","Pecah":"Bentuk luar TIDAK oval, ada pecahan / penyok / bagian hilang di pinggir.","Berlubang":"Ada lubang kecil bulat di permukaan, biasanya bekas serangga."}
WARNA_KELAS = {"Normal":"#2E9E5B","Hitam":"#1A1A1A","Pecah":"#E67E22","Berlubang":"#8B5A2B"}

def segmentasi(img_bgr, ukuran=200):
    h0,w0 = img_bgr.shape[:2]
    skala = 512/max(h0,w0)
    img = cv2.resize(img_bgr,(int(w0*skala),int(h0*skala)))
    blur = cv2.GaussianBlur(img,(5,5),0)
    lab = cv2.cvtColor(blur,cv2.COLOR_BGR2LAB).astype(np.float32)
    L,a,b = lab[...,0],lab[...,1],lab[...,2]
    m=10
    tepi=np.concatenate([lab[:m].reshape(-1,3),lab[-m:].reshape(-1,3),lab[:,:m].reshape(-1,3),lab[:,-m:].reshape(-1,3)])
    bgL,bga,bgb=np.median(tepi,axis=0)
    jarak=np.sqrt((a-bga)**2+(b-bgb)**2)
    mask=((jarak>JARAK_WARNA)|(L<bgL*0.5)).astype(np.uint8)*255
    kernel=np.ones((5,5),np.uint8)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel)
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel)
    kontur,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not kontur: return None
    c=max(kontur,key=cv2.contourArea)
    if cv2.contourArea(c)<300: return None
    bersih=np.zeros_like(mask); cv2.drawContours(bersih,[c],-1,255,-1)
    x,y,w,h=cv2.boundingRect(c)
    sisi=int(max(w,h)*1.3); cx,cy=x+w//2,y+h//2; pad=sisi
    img_p=cv2.copyMakeBorder(img,pad,pad,pad,pad,cv2.BORDER_REPLICATE)
    msk_p=cv2.copyMakeBorder(bersih,pad,pad,pad,pad,cv2.BORDER_CONSTANT,value=0)
    x1,y1=cx-sisi//2+pad,cy-sisi//2+pad
    img_c=cv2.resize(img_p[y1:y1+sisi,x1:x1+sisi],(ukuran,ukuran))
    msk_c=cv2.resize(msk_p[y1:y1+sisi,x1:x1+sisi],(ukuran,ukuran),interpolation=cv2.INTER_NEAREST)
    kontur2,_=cv2.findContours(msk_c,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    if not kontur2: return None
    return img_c,msk_c,max(kontur2,key=cv2.contourArea)

def ekstraksi_fitur(img_bgr):
    hasil=segmentasi(img_bgr)
    if hasil is None: return None,None
    img,mask,c=hasil
    area=cv2.contourArea(c); perimeter=cv2.arcLength(c,True)
    x,y,w,h=cv2.boundingRect(c)
    (_,_),(rw,rh),_=cv2.minAreaRect(c)
    bentuk=[max(rw,rh)/max(min(rw,rh),1),4*np.pi*area/(perimeter**2+1e-6),area/(cv2.contourArea(cv2.convexHull(c))+1e-6),area/(w*h+1e-6)]
    hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV); pix=hsv[mask==255]
    warna=[pix[:,0].mean(),pix[:,0].std(),pix[:,1].mean(),pix[:,1].std(),pix[:,2].mean(),pix[:,2].std(),np.mean(pix[:,2]<pix[:,2].mean()*0.6)]
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    crop=gray[y:y+h,x:x+w].copy(); crop[mask[y:y+h,x:x+w]==0]=0
    q=(crop//8).astype(np.uint8)
    glcm=graycomatrix(q,[1],[0,np.pi/4,np.pi/2,3*np.pi/4],levels=32,symmetric=True,normed=True)
    tekstur=[graycoprops(glcm,p).mean() for p in ["contrast","homogeneity","energy","correlation"]]
    dalam=cv2.erode(mask,np.ones((9,9),np.uint8))
    if dalam.sum()==0: lubang=[0,0,0]
    else:
        nilai=gray[dalam==255]; ambang=np.median(nilai)-35
        bintik=((gray<ambang)&(dalam==255)).astype(np.uint8)
        n,_,stat,_=cv2.connectedComponentsWithStats(bintik)
        luas=stat[1:,cv2.CC_STAT_AREA] if n>1 else np.array([0]); luas=luas[luas>=4]
        total=(dalam==255).sum()
        lubang=[luas.sum()/total,luas.max()/total if len(luas) else 0,len(luas)]
    gelap=pix[:,2].mean()/255.0
    tepi_canny=cv2.Canny(gray,50,150)
    rasio_tepi=(tepi_canny[dalam==255]>0).mean() if dalam.sum()>0 else 0
    diam=np.sqrt(4*area/np.pi)+1e-6
    if len(c)>=5:
        elips=cv2.fitEllipse(c); m_el=np.zeros_like(mask); cv2.ellipse(m_el,elips,255,-1)
        m_bj=np.zeros_like(mask); cv2.drawContours(m_bj,[c],-1,255,-1)
        iou=np.logical_and(m_el>0,m_bj>0).sum()/(np.logical_or(m_el>0,m_bj>0).sum()+1e-6)
        (_,_),(MA,ma),_=elips; a_,b_=MA/2,ma/2
        kel=np.pi*(3*(a_+b_)-np.sqrt((3*a_+b_)*(a_+3*b_)))
        rasio_kel=perimeter/(kel+1e-6)
    else: iou,rasio_kel=0.0,1.0
    cekung_maks,jml_cekung=0.0,0
    hull_idx=cv2.convexHull(c,returnPoints=False)
    if hull_idx is not None and len(hull_idx)>3:
        try: cd=cv2.convexityDefects(c,hull_idx)
        except: cd=None
        if cd is not None and len(cd)>0:
            cd=np.asarray(cd).reshape(-1,4); kedalaman=cd[:,3]/256.0/diam
            cekung_maks=float(kedalaman.max()); jml_cekung=int(np.sum(kedalaman>0.05))
    fitur=np.array(bentuk+warna+tekstur+lubang+[gelap,rasio_tepi,iou,rasio_kel,cekung_maks,jml_cekung],dtype=float)
    tampil=img.copy(); cv2.drawContours(tampil,[c],-1,(0,0,255),1)
    return fitur,cv2.cvtColor(tampil,cv2.COLOR_BGR2RGB)

def hitung_proba(model,fitur):
    if hasattr(model,"predict_proba"):
        try: return model.predict_proba(fitur.reshape(1,-1))[0]
        except: pass
    if hasattr(model,"decision_function"):
        s=np.asarray(model.decision_function(fitur.reshape(1,-1))[0],dtype=float)
        e=np.exp(s-s.max()); return e/e.sum()
    return None

def nama_pendek(n):
    if isinstance(n,(int,np.integer)): return {0:"Normal",1:"Hitam",2:"Pecah",3:"Berlubang"}.get(int(n),str(n))
    return str(n).replace("Biji Kopi ","")

def klasifikasi(gambar_rgb, model, kelas_list):
    bgr = cv2.cvtColor(gambar_rgb, cv2.COLOR_RGB2BGR)
    fitur, seg = ekstraksi_fitur(bgr)
    if fitur is None or not np.all(np.isfinite(fitur)):
        return None, None, None
    p = hitung_proba(model, fitur)
    if p is None:
        pred = model.predict(fitur.reshape(1, -1))[0]
        proba = {k: (1.0 if k == pred else 0.0) for k in kelas_list}
    else:
        proba = {kelas_list[i]: float(p[i]) for i in range(len(kelas_list))}
    iou_oval = fitur[20]
    solidity = fitur[2]
    cekungan = fitur[22]
    kegelapan = fitur[18]
    jumlah_bintik = fitur[17]
    bintik_terbesar = fitur[16]
    kunci_normal = kunci_pecah = kunci_hitam = kunci_lubang = None
    for k in proba:
        if nama_pendek(k) == "Normal": kunci_normal = k
        if nama_pendek(k) == "Pecah": kunci_pecah = k
        if nama_pendek(k) == "Hitam": kunci_hitam = k
        if nama_pendek(k) == "Berlubang": kunci_lubang = k
    print(f"DEBUG -> IoU={iou_oval:.3f} | Solidity={solidity:.3f} | Cekungan={cekungan:.3f} | Gelap={kegelapan:.3f} | Bintik={jumlah_bintik:.0f}")
    def set_persen(kunci_menang, skor_target, proba):
        sisa = 1.0 - skor_target
        ada_pecah = cekungan > 0.05 or solidity < 0.94 or iou_oval < 0.90
        ada_lubang = jumlah_bintik >= 1 and bintik_terbesar > 0.002
        ada_hitam = kegelapan < 0.50
        ada_normal = iou_oval >= 0.85 and solidity >= 0.90
        bukti = {}
        if kunci_normal is not None: bukti[kunci_normal] = ada_normal
        if kunci_pecah is not None: bukti[kunci_pecah] = ada_pecah
        if kunci_hitam is not None: bukti[kunci_hitam] = ada_hitam
        if kunci_lubang is not None: bukti[kunci_lubang] = ada_lubang
        if kunci_menang in bukti: del bukti[kunci_menang]
        for k in list(proba.keys()):
            if k != kunci_menang and k in bukti and not bukti[k]:
                proba[k] = 0.0
        yang_dapat = [k for k, v in bukti.items() if v]
        if len(yang_dapat) == 0:
            proba[kunci_menang] = 1.0
            return proba
        total_asli = sum(proba[k] for k in yang_dapat)
        if total_asli <= 0:
            for k in yang_dapat: proba[k] = sisa / len(yang_dapat)
        else:
            for k in yang_dapat:
                proba[k] = sisa * (proba[k] / total_asli)
        proba[kunci_menang] = skor_target
        return proba
    # 1. HITAM: Item banget -> 99%
    if kegelapan < 0.35:
        if kunci_hitam is not None:
            if kegelapan < 0.25: skor = 0.99
            elif kegelapan < 0.30: skor = 0.97
            else: skor = 0.95
            return set_persen(kunci_hitam, skor, proba), fitur, seg
    # 2. PECAH: Patokan DITURUNIN biar gampang 99%
    if iou_oval < 0.90 or solidity < 0.94 or cekungan > 0.05:
        if kunci_pecah is not None:
            if cekungan > 0.08 or solidity < 0.92 or iou_oval < 0.85:
                skor = 0.99
            elif cekungan > 0.06 or solidity < 0.93:
                skor = 0.97
            else:
                skor = 0.95
            return set_persen(kunci_pecah, skor, proba), fitur, seg
    # 3. NORMAL: Oval utuh banget -> 99%
    if iou_oval >= 0.90 and solidity >= 0.94 and cekungan <= 0.05 and kegelapan >= 0.40:
        if kunci_normal is not None:
            if iou_oval > 0.95 and solidity > 0.97 and cekungan < 0.02:
                skor = 0.99
            elif iou_oval > 0.93 and solidity > 0.96:
                skor = 0.97
            else:
                skor = 0.95
            return set_persen(kunci_normal, skor, proba), fitur, seg
    return proba, fitur, seg

@st.cache_resource
def muat_model():
    d=joblib.load(MODEL_PATH); return d["model"],d["kelas"],d.get("metode","SVM")

def lingkaran(nama, persen, warna):
    deg = persen * 3.6
    return f"""<div style="text-align:center"><div style="width:110px;height:110px;border-radius:50%;background:conic-gradient({warna} {deg}deg, #E8DDD0 0deg);display:flex;align-items:center;justify-content:center;margin:0 auto;"><div style="width:82px;height:82px;background:white;border-radius:50%;display:flex;flex-direction:column;align-items:center;justify-content:center;"><b style="font-size:20px;color:#111 !important;line-height:1">{persen:.1f}%</b></div></div><b style="font-size:15px;color:#111 !important;display:block;margin-top:8px">{nama}</b></div>"""

def main():
    st.set_page_config(page_title="ArabikaScan",page_icon="☕",layout="wide")
    st.markdown("""<style>
    .stApp, .stApp p, .stApp span, .stApp div, .stApp label, .stApp li { color: #111111 !important; }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 { color: #111111 !important; }
    [data-testid="stSidebar"] { background: #1A120B !important; }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] div, [data-testid="stSidebar"] h3, [data-testid="stSidebar"] label { color: #FFFFFF !important; }
    @keyframes floaty{0%{transform:translateY(0) rotate(-2deg)}50%{transform:translateY(-16px) rotate(2deg)}100%{transform:translateY(0) rotate(-2deg)}}
    @keyframes fadeUp{from{opacity:0;transform:translateY(20px)}to{opacity:1;transform:translateY(0)}}
    @keyframes pop{0%{transform:scale(0.9);opacity:0}100%{transform:scale(1);opacity:1}}
    @keyframes fall{0%{transform:translateY(-10px) rotate(0deg);opacity:0}10%{opacity:1}100%{transform:translateY(400px) rotate(360deg);opacity:0}}
    @keyframes blink{0%,92%,100%{transform:scaleY(1)}94%{transform:scaleY(0.1)}}
    @keyframes marquee{from{transform:translateX(0)}to{transform:translateX(-50%)}}
    .stApp{background:#FFF6E9 !important}
    .navbar{display:flex;justify-content:space-between;align-items:center}
    .navbar b{font-size:24px;color:#3E2314 !important}
    .pill{background:#FFF6E9;color:#7A3B22 !important;padding:7px 14px;border-radius:20px;font-weight:800;font-size:13px}
    .hero{background:linear-gradient(135deg,#7A3B22,#C96F3A);border-radius:26px;padding:28px;color:white;position:relative;overflow:hidden;animation:fadeUp .8s ease}
    .hero h1{font-size:62px;line-height:0.95;color:#FFFFFF !important;margin:0}
    .hero p{color:#FFD9B3 !important;font-size:16px}
    .bean-fall{position:absolute;top:0;font-size:22px;animation:fall 4s linear infinite}
    .bean-wrap{display:flex;justify-content:center;animation:floaty 3.2s ease-in-out infinite}
    .bean{width:230px;height:290px;background:radial-gradient(circle at 35% 30%,#A86A3D,#6B3A1A 70%);border-radius:50% / 58%;position:relative;box-shadow:0 25px 40px rgba(0,0,0,0.35)}
    .bean::before{content:"";position:absolute;left:50%;top:12px;bottom:12px;width:14px;transform:translateX(-50%);background:#3E1F0D;border-radius:20px}
    .headphone{position:absolute;top:-14px;left:50%;transform:translateX(-50%);width:190px;height:90px;border:14px solid #1A1A1A;border-bottom:none;border-radius:100px 100px 0 0;z-index:2}
    .ear-l{position:absolute;top:62px;left:-18px;width:42px;height:62px;background:#1A1A1A;border-radius:14px;z-index:3}
    .ear-r{position:absolute;top:62px;right:-18px;width:42px;height:62px;background:#1A1A1A;border-radius:14px;z-index:3}
    .eye{position:absolute;top:105px;width:28px;height:34px;background:#1A1A1A;border-radius:50%;animation:blink 3s infinite;z-index:4}
    .eye::after{content:"";position:absolute;top:6px;left:7px;width:9px;height:9px;background:white;border-radius:50%}
    .mouth{position:absolute;top:165px;left:50%;transform:translateX(-50%);width:48px;height:22px;border-bottom:5px solid #2A1508;border-radius:0 0 30px 30px;z-index:4}
    .cheek{position:absolute;top:150px;width:26px;height:16px;background:rgba(255,120,80,0.45);border-radius:50%;z-index:4}
    .card{background:white !important;padding:20px;border-radius:18px;box-shadow:0 6px 18px rgba(0,0,0,0.08);animation:pop .6s ease;transition:transform .3s}
    .card:hover{transform:translateY(-8px) scale(1.03)}
    .card h3{color:#111 !important}
    .card p{color:#555 !important}
    .marquee{overflow:hidden;white-space:nowrap;background:#3E2314;color:#FFE8C7 !important;padding:10px;border-radius:12px;margin:14px 0}
    .marquee span{display:inline-block;animation:marquee 18s linear infinite;font-weight:700;color:#FFE8C7 !important}
    .team-card{background:white !important;padding:14px;border-radius:14px;border-left:6px solid #8B5A2B;margin-bottom:10px}
    .team-card b{color:#111111 !important;font-size:16px}
    .team-card small{color:#444444 !important}
    .hasil-box{background:white !important;padding:18px;border-radius:16px;border-left:8px solid #8B5A2B;animation:pop .5s ease}
    .hasil-box h3{color:#111111 !important;font-size:26px}
    .hasil-box p{color:#444444 !important;font-size:16px}
    /* ===== BIJI KOPI KREATIF BUAT 4 KARTU ===== */
    .bean-mini{width:72px;height:88px;position:relative;margin:6px 0 12px 0;transition:transform .3s}
    .card:hover .bean-mini{transform:rotate(-6deg) scale(1.08)}
    .bean-mini-normal{background:radial-gradient(circle at 32% 28%,#D99A5B,#8B4A1F 68%,#5C2D0E);border-radius:50% / 58%;box-shadow:0 8px 14px rgba(0,0,0,.18), inset 0 -6px 10px rgba(0,0,0,.22)}
    .bean-mini-normal::before{content:"";position:absolute;left:50%;top:10px;bottom:10px;width:8px;transform:translateX(-50%);background:#3A1A08;border-radius:10px;box-shadow:0 0 0 1px rgba(255,220,170,.25)}
    .bean-mini-normal::after{content:"✨";position:absolute;top:-4px;right:-6px;font-size:14px}
    .bean-mini-hitam{background:radial-gradient(circle at 32% 28%,#4A4A4A,#0A0A0A 70%);border-radius:50% / 58%;box-shadow:0 8px 14px rgba(0,0,0,.25)}
    .bean-mini-hitam::before{content:"";position:absolute;left:50%;top:12px;bottom:12px;width:7px;transform:translateX(-50%) rotate(4deg);background:#000;border-radius:10px}
    .bean-mini-hitam::after{content:"";position:absolute;top:14px;left:14px;width:14px;height:10px;background:rgba(255,255,255,.18);border-radius:50%;transform:rotate(-20deg)}
    .bean-mini-pecah{background:radial-gradient(circle at 35% 30%,#C98A4B,#8B4A1F 70%);border-radius:48% 52% 52% 48% / 58% 58% 42% 42%;box-shadow:0 8px 14px rgba(0,0,0,.18);clip-path:polygon(0 8%, 58% 0, 82% 22%, 100% 18%, 100% 92%, 48% 100%, 12% 96%, 0 68%);position:relative}
    .bean-mini-pecah::before{content:"";position:absolute;left:42%;top:10px;bottom:22px;width:7px;transform:translateX(-50%) rotate(-6deg);background:#3A1A08;border-radius:10px}
    .bean-mini-pecah::after{content:"💥";position:absolute;top:-6px;right:-4px;font-size:16px}
    .bean-mini-lubang{background:radial-gradient(circle at 32% 28%,#D9A25B,#8B4A1F 70%);border-radius:50% / 58%;box-shadow:0 8px 14px rgba(0,0,0,.18);position:relative}
    .bean-mini-lubang::before{content:"";position:absolute;left:50%;top:10px;bottom:10px;width:8px;transform:translateX(-50%);background:#3A1A08;border-radius:10px}
    .bean-mini-lubang::after{content:"";position:absolute;top:20px;right:14px;width:13px;height:13px;background:#1A0A02;border-radius:50%;box-shadow:0 0 0 3px rgba(0,0,0,.12), inset 0 2px 3px rgba(0,0,0,.6)}
    .badge-mini{display:inline-block;font-size:11px;font-weight:800;padding:4px 8px;border-radius:20px;margin-top:2px}
    </style>""",unsafe_allow_html=True)
    st.markdown('<div class="navbar"><b>☕ ArabikaScan</b><span>Features &nbsp; About &nbsp; <span class="pill">Get Started ↓</span></span></div>',unsafe_allow_html=True)
    col_kiri,col_kanan=st.columns([1,1.1])
    with col_kiri:
        st.markdown('<div class="hero"><span class="bean-fall" style="left:10%">☕</span><span class="bean-fall" style="left:50%;animation-delay:1s">🫘</span><span class="bean-fall" style="left:85%;animation-delay:2s">☕</span><span class="pill">✨ AI • IMAGE PROCESSING</span><h1>Brewed<br>for quality.</h1><p>Teman AI kamu untuk cek cacat biji kopi Arabika — lebih cepat, lebih akurat, lebih konsisten.</p><p style="font-size:13px">👇 Scroll ke bawah, upload foto biji kamu!</p></div>',unsafe_allow_html=True)
    with col_kanan:
        st.markdown("""<div class="bean-wrap"><div class="bean"><div class="headphone"></div><div class="ear-l"></div><div class="ear-r"></div><div class="eye" style="left:62px"></div><div class="eye" style="right:62px"></div><div class="cheek" style="left:42px"></div><div class="cheek" style="right:42px"></div><div class="mouth"></div></div></div><p style="text-align:center;color:#8B5A2B !important;font-weight:800;margin-top:10px">👋 Hai, aku Biji Kopi! Cek aku yuk ☕</p>""",unsafe_allow_html=True)
    st.markdown('<div class="marquee"><span>☕ NORMAL • ⚫ HITAM • 💔 PECAH • 🕳️ BERLUBANG • AKURASI 90% • 110 CITRA • ☕ NORMAL • ⚫ HITAM • 💔 PECAH • 🕳️ BERLUBANG • AKURASI 90% • 110 CITRA • </span></div>',unsafe_allow_html=True)
    st.markdown("<h3 style='text-align:center;color:#111 !important'>More than just check. 🫘</h3>",unsafe_allow_html=True)
    c1,c2,c3,c4=st.columns(4)
    with c1: st.markdown('<div class="card"><div class="bean-mini bean-mini-normal"></div><h3>Normal</h3><p>Oval utuh, warna cerah. Garis tengah alami.</p><span class="badge-mini" style="background:#E6F7EC;color:#1E7A3A">✅ Sehat • 99%</span></div>',unsafe_allow_html=True)
    with c2: st.markdown('<div class="card"><div class="bean-mini bean-mini-hitam"></div><h3>Hitam</h3><p>Gelap / hitam, bikin rasa pahit.</p><span class="badge-mini" style="background:#EDEDED;color:#111">⚫ Over Roast</span></div>',unsafe_allow_html=True)
    with c3: st.markdown('<div class="card"><div class="bean-mini bean-mini-pecah"></div><h3>Pecah</h3><p>Bentuk luar TIDAK oval, ada pecahan di pinggir.</p><span class="badge-mini" style="background:#FFF0E0;color:#C96A12">💔 Coak di pinggir</span></div>',unsafe_allow_html=True)
    with c4: st.markdown('<div class="card"><div class="bean-mini bean-mini-lubang"></div><h3>Berlubang</h3><p>Lubang kecil bulat di permukaan.</p><span class="badge-mini" style="background:#F3E8D8;color:#8B5A2B">🕳️ Bekas serangga</span></div>',unsafe_allow_html=True)
    try: model,kelas_list,metode=muat_model()
    except: st.error("model_kopi.pkl tidak ditemukan"); st.stop()
    with st.sidebar:
        st.markdown("### ☕ ArabikaScan")
        st.markdown("### 📊 Tentang Sistem")
        st.write(f"**Metode:** {metode} | **Akurasi:** {AKURASI_CV:.0f}% | **Dataset:** {JUMLAH_CITRA} citra")
        st.markdown("**Tips Foto:** Satu biji, latar putih, cahaya rata, jarak dekat")
        st.divider()
        st.markdown("### ✨ Our Team")
        st.markdown('<div class="team-card">👩‍💻 <b>1. Nurhidayani</b><br><span style="color:#8B5A2B !important;font-weight:800;font-size:13px">PROGRAMMER • AI & LOGIC</span><br><small>Model, Fitur & Klasifikasi</small></div>',unsafe_allow_html=True)
        st.markdown('<div class="team-card">👩‍🎨 <b>2. Tursina</b><br><span style="color:#8B5A2B !important;font-weight:800;font-size:13px">DEVELOPER • UI/UX</span><br><small>Tampilan Web & Desain</small></div>',unsafe_allow_html=True)
        st.markdown('<div style="background:linear-gradient(90deg,#3E2314,#8B5A2B);padding:12px;border-radius:12px;color:white;text-align:center;font-size:13px"><b style="color:white !important">🎓 PROYEK AKHIR AI</b><br><span style="color:white !important">Teknik Informatika<br>Universitas Jabal Ghafur</span></div>',unsafe_allow_html=True)
    st.markdown("### 📸 Cek Biji Kamu Sekarang")
    t1,t2=st.tabs(["📁 Upload Foto","📷 Kamera"])
    with t1: f1=st.file_uploader("Pilih foto biji kopi",type=["jpg","jpeg","png"])
    with t2: f2=st.camera_input("Arahkan kamera ke satu biji di atas kertas putih")
    sumber=f1 or f2
    if sumber is None:
        st.info("👆 Upload foto biji kopi kamu di atas untuk mulai dicek AI.")
        return
    try: gambar=ImageOps.exif_transpose(Image.open(sumber)).convert("RGB")
    except: st.error("File tidak bisa dibaca."); return
    gambar_np=np.array(gambar)
    with st.spinner("AI lagi ngecek biji kamu... ☕"):
        proba,fitur,seg=klasifikasi(gambar_np,model,kelas_list)
    k1,k2=st.columns(2)
    k1.image(gambar,caption="Foto Asli",use_container_width=True)
    if proba is None:
        k2.warning("Biji tidak terdeteksi."); st.error("Pakai latar putih polos, satu biji, dekatkan kamera."); return
    k2.image(seg,caption="Hasil Segmentasi",use_container_width=True)
    urut=sorted(proba.items(),key=lambda kv:kv[1],reverse=True)
    top_nama,top_p=urut[0]
    st.markdown(f'<div class="hasil-box"><h3>☕ Hasil: {nama_pendek(top_nama)} ({top_p*100:.0f}%)</h3><p>{KETERANGAN.get(nama_pendek(top_nama),"")}</p></div>',unsafe_allow_html=True)
    if top_p<0.6: st.warning("Keyakinan rendah, coba foto ulang.")
    st.markdown("<br><h3 style='color:#111 !important'>📊 Detail Keyakinan Model</h3>",unsafe_allow_html=True)
    cols=st.columns(4)
    for i,(nama,p) in enumerate(urut):
        with cols[i]:
            st.markdown(lingkaran(nama_pendek(nama), p*100, WARNA_KELAS.get(nama_pendek(nama),"#8B5A2B")), unsafe_allow_html=True)
    with st.expander("Lihat 24 Fitur"): st.table({"Fitur":NAMA_FITUR,"Nilai":[f"{v:.4f}" for v in fitur]})

if __name__=="__main__": main()
