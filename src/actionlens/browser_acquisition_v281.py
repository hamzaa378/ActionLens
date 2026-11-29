"""Browser alternative for the locked second batch. No network calls or label scoring."""
from __future__ import annotations
import html, re, shutil, tempfile
from pathlib import Path
from urllib.parse import urlsplit
from . import batch_acquisition_v250 as acq
from .training_cohort_v160 import CohortError

BASES={'55':'https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d',
       '100':'https://data.bris.ac.uk/datasets/2g1n6qdydwa9u22shpxqzp0t8m'}
LINKS=Path('reports/v280/browser_download_links.html')


def direct_url(root,row):
    vid=row['video_id'];pid=row['participant_id'];key=row['remote_key'];version=row['source_version']
    if not re.fullmatch(r'P\d{2,3}_\d{2,3}',vid) or vid.split('_')[0]!=pid:
        raise CohortError('Unsafe video identity')
    allowed={f'{pid}/videos/{vid}.MP4',f'videos/train/{pid}/{vid}.MP4',f'videos/test/{pid}/{vid}.MP4'}
    if key not in allowed:raise CohortError('Unexpected video remote path')
    if version=='errata':
        matches=[r['dropbox_path'] for r in acq.csv_rows(root/acq.REPO/'data/errata.csv') if r['rdsf_path']==key]
        if len(matches)!=1:raise CohortError('Ambiguous errata URL')
        u=matches[0];parts=urlsplit(u)
        if parts.scheme!='https' or parts.hostname not in ('www.dropbox.com','dropbox.com','dl.dropboxusercontent.com') or parts.username or parts.password or parts.port not in (None,443):
            raise CohortError('Unrecognized errata host; use official downloader')
        return u
    if version not in BASES:raise CohortError('Unknown source version')
    expected=f'{pid}/videos/{vid}.MP4' if version=='100' else None
    if (expected is not None and key!=expected) or (version=='55' and not key.startswith('videos/')):
        raise CohortError('Remote path/version mismatch')
    return BASES[version]+'/'+key


def export_links(root,plan):
    rows=[]
    for row in plan['videos']:
        vid=row['video_id'];final=acq.paths(root,row)
        try:
            url=direct_url(root,row)
            link=f'<a href="{html.escape(url,quote=True)}" target="_blank" rel="noopener noreferrer">Open video download</a>'
        except (CohortError,OSError,ValueError) as exc:
            link=html.escape(str(exc))+' — use parallel downloader.'
        rows.append(f'<tr><td>{html.escape(vid)}.MP4</td><td>{html.escape(row["role"])}</td><td>{html.escape(row["expected_md5"])}</td><td>{"Local file present; verify by audit" if final.exists() else link}</td></tr>')
    target=root/LINKS;target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>ActionLens batch download links</title><style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:0 20px}td,th{padding:12px;text-align:left;border-bottom:1px solid #ccc}table{border-collapse:collapse}a{color:#0757ab}</style><h1>ActionLens locked second batch</h1><p>Open up to three links at a time. If a video plays in the browser, use Save video as or Ctrl+S. Save each original MP4 with its exact filename in Downloads. Do not transcode. Import only after all transfers finish. The importer verifies MD5 and FFprobe before accepting a file; do not run browser downloads and CMD acquisition for the same videos at the same time.</p><table><thead><tr><th>Filename</th><th>Role</th><th>Official MD5</th><th>Download</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table></html>',encoding='utf-8')
    return {'status':'BROWSER_LINKS_EXPORTED','path':str(target),'count':plan['count'],'plan_fingerprint':plan['fingerprint']}


def import_one(root,row,ffprobe,folder):
    final=acq.paths(root,row);staged=acq.paths(root,row,True)
    if final.exists():return acq.media_receipt(final,row,ffprobe)
    if staged.exists():
        try:receipt=acq.media_receipt(staged,row,ffprobe)
        except CohortError:pass
        else:
            acq.promote(staged,final);return receipt
    source=folder/(row['video_id']+'.MP4')
    if not source.is_file() or source.is_symlink():raise CohortError('Browser file missing; save exact filename '+source.name)
    receipt=acq.media_receipt(source,row,ffprobe)
    if acq.free_bytes(root)-receipt['bytes']<acq.RESERVE:raise CohortError('Insufficient space to copy browser file and preserve 10 GiB reserve')
    staged.parent.mkdir(parents=True,exist_ok=True)
    # Never touch existing downloader partials or the original browser file.
    with tempfile.TemporaryDirectory(prefix='browser_import_',dir=staged.parent) as tmp:
        copy=Path(tmp)/source.name
        shutil.copyfile(source,copy)
        checked=acq.media_receipt(copy,row,ffprobe)
        if checked!=receipt:raise CohortError('Browser file changed during copy')
        acq.promote(copy,final)
    return receipt
