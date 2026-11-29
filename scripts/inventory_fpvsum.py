"""List available FPVSum metadata only; do not download third-party online videos."""
from pathlib import Path
import json
import sys
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
source=ROOT/'datasets/fpvsum/source'
out=ROOT/'reports/fpvsum_inventory.json'
out.parent.mkdir(parents=True,exist_ok=True)
crawler=source/'crawler'
annot=source/'annotation'
files=[str(x.relative_to(source)) for folder in (crawler,annot) for x in folder.rglob('*') if x.is_file()] if source.is_dir() else []
report={'source_available':(source/'.git').exists(),'file_count':len(files),
  'files':sorted(files)[:500], 'created_utc':datetime.now(timezone.utc).isoformat(),
  'notes':'Source/catalog inventory only. Does not verify YouTube video availability or label completeness.'}
out.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print('FPVSUM_SOURCE_AVAILABLE:',report['source_available'])
print('FPVSUM_CATALOG_ANNOTATION_FILES:',len(files))
print('OUTPUT:',out)
sys.exit(0 if report['source_available'] else 2)
