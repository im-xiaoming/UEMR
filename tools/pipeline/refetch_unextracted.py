"""Download the HT-Step videos that have no features yet and upload them to HF as tar shards.

  python tools/pipeline/refetch_unextracted.py --cookies www.youtube.com_cookies.txt
  python tools/pipeline/refetch_unextracted.py --dry-run            # only print the list sizes

What to download: every video of annotations.json (train + val_seen) with no k400 feature file in
datasets/k400_feats, minus the videos an earlier run (dl/done/*.json on nguyenminh04/htstep-feats) found
gone for good (private, removed, unavailable). Videos that were only blocked or rate-limited are tried again.

The list is cut into chunks of `chunk_size` videos named r000, r001, ... (fixed order, so a rerun gives the
same chunks). Per chunk: download with the Downloader of download_videos.py (block pauses, resume, results.csv),
pack <out>/<chunk>/*.mp4 into videos/htstep_videos_<chunk>.tar and upload it to `repo` together with
<out>/results.csv and the chunk list. A chunk already in the repo is skipped, so a stopped run just resumes.
"""
import argparse
import json
import os
import shutil
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import download_videos as dv  # noqa: E402

CONFIG = {
    'annotations': os.path.join(ROOT, 'datasets', 'annotations.json'),
    'feats': os.path.join(ROOT, 'datasets', 'k400_feats'),   # a video with <id>.npz here is done
    'ids': '',                             # file with the ids in order (one per line): skips the feats/annotations lookup
    'subsets': ['train', 'val_seen'],
    'repo': 'nguyenminh04/htstep-videos',
    'private': True,                       # used only when the repo has to be created
    'out': os.path.join(ROOT, 'htstep_videos', 'refetch'),
    'chunk_size': 100,
    'chunk_prefix': 'r',                   # another prefix (rx) for a later pass over --ids, so the r* chunks stay done; not x: HF rejects paths with /x00
    'keep_local': False,                   # True: keep the chunk's mp4 files after the upload (~135 GB in all)
    'dry_run': False,
    # passed on to the Downloader of download_videos.py
    'jobs': 3,
    'cookies': [],
    'format': dv.CONFIG['format'],
    'sleep': 3,
    'block_wait': 30,
    'block_tries': 3,
    'retry_failed': False,
}

# no playable format usually means the JS challenge was not solved (deno / yt-dlp-ejs missing): try again later
dv.RETRY = dv.RETRY + ('Requested format is not available',)

GONE = ('Private video', 'is private', 'unavailable', 'no longer available', 'been removed', 'terminated',
        'does not exist', 'not available in your country')


def video_ids(a, api, tok):
    """Ids to download, in a fixed order."""
    from huggingface_hub import hf_hub_download
    db = json.load(open(a.annotations))
    db = db.get('database', db)
    have = {f[:-4] for f in os.listdir(a.feats) if f.endswith('.npz')}
    want = sorted(v for v, i in db.items() if i.get('subset') in a.subsets and v not in have)
    gone = set()
    for f in api.list_repo_files(dv.REPO, repo_type='dataset'):
        if f.startswith('dl/done/'):
            d = json.load(open(hf_hub_download(dv.REPO, f, repo_type='dataset', token=tok)))
            gone |= {v for v, why in d.get('failed', {}).items()
                     if any(g in why for g in GONE) and not any(b in why for b in dv.BLOCK)}
    todo = [v for v in want if v not in gone]
    print('no features: %d | gone for good earlier: %d | to download: %d'
          % (len(want), len(set(want) & gone), len(todo)), flush=True)
    return todo


def upload(api, tries=8, **kw):
    """api.upload_file, tried again after rate limits (429) and dropped connections: waits 1, 2, 4, ... 30 min."""
    import time
    for k in range(tries):
        try:
            return api.upload_file(**kw)
        except Exception as e:   # noqa: BLE001 - HF raises several types for the same network trouble
            if k == tries - 1:
                raise
            wait = min(60 * 2 ** k, 1800)
            print('%s upload of %s failed (%s): retry in %d min' % (time.strftime('%H:%M:%S'), kw['path_in_repo'],
                                                                     str(e).splitlines()[0][:100], wait // 60), flush=True)
            time.sleep(wait)


def pack_and_upload(a, api, chunk, ids):
    folder = os.path.join(a.out, chunk)
    mp4 = sorted(f for f in os.listdir(folder) if f.endswith('.mp4')) if os.path.isdir(folder) else []
    tar = os.path.join(a.out, 'htstep_videos_%s.tar' % chunk)
    with tarfile.open(tar, 'w') as t:   # mp4 is already compressed: plain tar
        for f in mp4:
            t.add(os.path.join(folder, f), arcname='%s/%s' % (chunk, f))
    lst = os.path.join(a.out, 'chunk_%s.json' % chunk)
    json.dump({'ids': ids, 'ok': [f[:-4] for f in mp4]}, open(lst, 'w'))
    if mp4:
        upload(api, path_or_fileobj=tar, path_in_repo='videos/htstep_videos_%s.tar' % chunk, repo_id=a.repo,
                        repo_type='dataset', commit_message='chunk %s: %d/%d videos' % (chunk, len(mp4), len(ids)))
    upload(api, path_or_fileobj=os.path.join(a.out, 'results.csv'), path_in_repo='results.csv', repo_id=a.repo,
                    repo_type='dataset', commit_message='results after %s' % chunk)
    # the list marks the chunk as done (a rerun skips it): upload it last, after the tar is safely in the repo
    upload(api, path_or_fileobj=lst, path_in_repo='lists/%s.json' % chunk, repo_id=a.repo, repo_type='dataset',
                    commit_message='list %s' % chunk)
    os.remove(tar)
    if not a.keep_local:
        shutil.rmtree(folder, ignore_errors=True)
    print('uploaded chunk %s: %d/%d videos' % (chunk, len(mp4), len(ids)), flush=True)


def main(a):
    from huggingface_hub import HfApi
    tok = dv.hf_token()
    api = HfApi(token=tok)
    todo = open(a.ids).read().split() if a.ids else video_ids(a, api, tok)
    chunks = [('%s%03d' % (a.chunk_prefix, k), todo[i:i + a.chunk_size]) for k, i in enumerate(range(0, len(todo), a.chunk_size))]
    if a.dry_run:
        print('%d chunks of %d' % (len(chunks), a.chunk_size))
        return
    api.create_repo(a.repo, repo_type='dataset', private=a.private, exist_ok=True)
    done = {f[len('lists/'):-5] for f in api.list_repo_files(a.repo, repo_type='dataset') if f.startswith('lists/')}
    os.makedirs(a.out, exist_ok=True)
    for chunk, ids in chunks:
        if chunk in done:
            continue
        dl = dv.Downloader(a)
        dl.run([(chunk, v) for v in ids])
        dl.log.close()
        pack_and_upload(a, api, chunk, ids)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, v in CONFIG.items():
        opt = '--' + k.replace('_', '-')
        if isinstance(v, bool):
            p.add_argument(opt, action=argparse.BooleanOptionalAction, default=v)
        elif isinstance(v, list):
            p.add_argument(opt, nargs='*', default=v)
        else:
            p.add_argument(opt, type=type(v), default=v)
    a = p.parse_args()
    if not shutil.which('yt-dlp'):
        os.environ['PATH'] = os.path.dirname(sys.executable) + os.pathsep + os.environ['PATH']
    main(a)
