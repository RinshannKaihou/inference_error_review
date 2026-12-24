"""Independent evidence for public issue/PR audits; no production scan state writes."""
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

SCRIPTS = Path(os.environ.get('HERMES_HOME') or '/root/.hermes/profiles/third') / 'scripts'
GITHUB = re.compile(r'https://github\.com/([\w-]+/[\w.-]+)/(issues|pull)/([0-9]+)/?', re.ASCII)


def run(*args):
    proc = subprocess.run([sys.executable, *args], capture_output=True, text=True, timeout=100, check=True)
    data = json.loads(proc.stdout)
    if data.get('complete') is not True:
        raise ValueError('incomplete pagination')
    return data


def gh(endpoint):
    return run(SCRIPTS / 'gh_api.py', 'repos/' + endpoint, '--max-pages', '5', '--timeout', '15')['data']


def github(url, match, public):
    repo, kind, num = match.groups()
    if repo not in public:
        info = gh(repo)
        if info.get('visibility') != 'public' or info['full_name'].lower() != repo.lower():
            raise ValueError('not public')
        public.add(repo)
    path = f'{repo}/issues/{num}'
    target = path if kind == 'issues' else f'{repo}/pulls/{num}'
    obj = gh(target)
    if obj['html_url'].lower() != url.rstrip('/').lower():
        raise ValueError('unexpected target')
    doc = {k: obj.get(k) for k in ('html_url', 'title', 'state', 'merged_at', 'body')}
    events = gh(path + '/timeline')
    doc['comments'] = [(x['html_url'], x.get('author_association'), x.get('body'))
                       for x in events if x['event'] == 'commented']
    if len(doc['comments']) != obj['comments']:
        raise ValueError('comments changed')
    if kind == 'pull':
        doc['reviews'] = [(x['html_url'], x.get('author_association'), x['state'], x.get('body'))
                          for x in gh(target + '/reviews')]
        doc['review_comments'] = [(x['html_url'], x.get('author_association'), x['path'], x.get('body'))
                                  for x in gh(target + '/comments')]
        if len(doc['review_comments']) != obj['review_comments']:
            raise ValueError('review comments changed')
    related = []
    for event in events:
        issue = (event.get('source') or {}).get('issue') or {}
        link = issue.get('html_url', '')
        if issue.get('pull_request') and link.lower().startswith(f'https://github.com/{repo}/pull/'.lower()):
            related.append(link)
    return doc, related


def gitcode(url):
    with tempfile.TemporaryDirectory() as tmp:
        info = run(SCRIPTS / 'fault_scan_sources/collect.py', 'detail', url, '--output-dir', tmp)
        data = json.loads((Path(info['detail']) / 'detail.json').read_text())
        comments = [json.loads(line).get('body') for line in Path(info['comments']).read_text().splitlines()]
        return dict(url=info['url'], title=data['title'], state=data['state'],
                    body=Path(info['body_path']).read_text(), comments=comments)


def collect(entry):
    queue = [v['url'].split('#')[0].split('?')[0] for v in entry['evidence']
             if v['kind'] in ('github_issue', 'github_pr', 'gitcode_issue', 'gitcode_pr')]
    docs, public = {}, set()
    for url in queue:
        if url in docs:
            continue
        if len(docs) >= 10:
            raise ValueError('too many sources')
        match = GITHUB.fullmatch(url)
        if match:
            docs[url], links = github(url, match, public)
            if match[2] == 'issues':
                queue.extend(links)
        elif re.fullmatch(r'https://(?:gitcode|atomgit)\.com/[\w-]+/[\w.-]+/(?:issues|merge_requests|pulls?)/[\w-]+/?', url, re.ASCII):
            docs[url] = gitcode(url)
        else:
            raise ValueError('unsupported tracker URL')
    if not docs:
        return None
    text = json.dumps(docs, ensure_ascii=False)
    if len(text) > 60000:
        raise ValueError('oversized evidence')
    return text
