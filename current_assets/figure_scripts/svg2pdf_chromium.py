import sys
from playwright.sync_api import sync_playwright
svg,pdf,png,w,h=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],sys.argv[5]
html=f"<html><head><style>@page{{size:{w} {h};margin:0}}body{{margin:0}}</style></head><body>{open(svg).read().split('?>',1)[-1]}</body></html>"
with sync_playwright() as p:
    b=p.chromium.launch(); pg=b.new_page(device_scale_factor=3)
    pg.set_content(html); pg.wait_for_timeout(500)
    pg.pdf(path=pdf,width=w,height=h,print_background=True)
    pg.locator('svg').first.screenshot(path=png); b.close()
