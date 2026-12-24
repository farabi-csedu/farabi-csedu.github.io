"""Turn every post in posts.json into a page, and show its preview on the Writing page.

Run it from anywhere:  python3 writing/build.py

To add a post:
 1. Make a folder in writing/ with post.md, its images, and preview.png (1200 x 630, shown when the link is shared).
 2. Add one entry to posts.json: address (the folder's name), title, date, description, and image,
    which is one of the post's own images. The Writing page crops it to a small square.

post.md is the text:
    ## Heading      **bold**   *italic*   `code`   [link](https://...)
    - list item     1. numbered item     | a table | with | bars |      ```python for a code box
    ![what the image shows](image.webp)
                  Every figure is as wide as the text, 612 px on a laptop. Draw its labels at 11 px or more at that width.
    ~ a small gray note, such as a credit at the end or a caption under a figure
If image-phone.webp sits next to image.webp, phones get that one instead.
"""
import html
import json
import re
import struct
from datetime import date
from pathlib import Path

SITE = 'https://farabi-csedu.github.io/'
AUTHOR = 'Kazi Farabi Bin Akhter'
HERE = Path(__file__).resolve().parent
CONTENTS_FROM = 6  # a post with this many headings gets a contents list


def size(path):
    """Width and height of a PNG or WebP, so the page doesn't jump while images load."""
    b = path.read_bytes()[:32]
    if b[:4] == b'\x89PNG':
        return struct.unpack('>II', b[16:24])
    if b[12:16] == b'VP8X':
        return 1 + int.from_bytes(b[24:27], 'little'), 1 + int.from_bytes(b[27:30], 'little')
    if b[12:16] == b'VP8L':
        n = int.from_bytes(b[21:25], 'little')
        return 1 + (n & 0x3FFF), 1 + (n >> 14 & 0x3FFF)
    if b[12:16] == b'VP8 ':
        w, h = struct.unpack('<HH', b[26:30])
        return w & 0x3FFF, h & 0x3FFF
    raise SystemExit(f'{path}: save this image as PNG or WebP')


def inline(text):
    parts = re.split(r'(`[^`]+`)', text)
    for i, part in enumerate(parts):
        if i % 2:
            parts[i] = f'<code>{html.escape(part[1:-1], quote=False)}</code>'
            continue
        part = html.escape(part, quote=False)
        part = re.sub(r'\[([^\]]+)\]\(([^)\s]+)\)', lambda m: f'<a href="{m[2]}">{m[1]}</a>', part)
        part = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', part)
        parts[i] = re.sub(r'\*(.+?)\*', r'<em>\1</em>', part)
    return ''.join(parts)


def figure(folder, alt, name, first):
    if not alt.strip():
        raise SystemExit(f'{folder.name}: {name} needs a description between the square brackets')
    w, h = size(folder / name)
    phone = name.replace('.', '-phone.')
    source = ''
    if (folder / phone).exists():
        pw, ph = size(folder / phone)
        source = f'<source media="(max-width: 600px)" srcset="{phone}" width="{pw}" height="{ph}">'
    lazy = '' if first else ' loading="lazy"'
    img = f'<img src="{name}" alt="{html.escape(alt)}" width="{w}" height="{h}"{lazy}>'
    return f'<figure><picture>{source}{img}</picture></figure>'


def table(lines):
    rows = [[c.strip() for c in line.strip('|').split('|')] for line in lines]
    head, body = rows[0], rows[2:]
    number = [all(re.fullmatch(r'[+−-]?[\d.,%]*', r[c].strip('*')) for r in body) for c in range(len(head))]

    def cell(tag, c, text):
        cls = ' class="n"' if number[c] else ''
        return f'<{tag}{cls}>{inline(text)}</{tag.split()[0]}>'

    out = ['<table>', '<thead><tr>' + ''.join(cell('th scope="col"', c, t) for c, t in enumerate(head)) + '</tr></thead>', '<tbody>']
    out += ['<tr>' + ''.join(cell('td', c, t) for c, t in enumerate(r)) + '</tr>' for r in body]
    return '\n'.join(out + ['</tbody>', '</table>'])


def code(lines):
    return '<pre><code>' + ''.join(f'<span>{html.escape(line, quote=False)}</span>' for line in lines) + '</code></pre>'


def render(folder, text):
    blocks, out, heads, images = [], [], [], 0
    for n, part in enumerate(re.split(r'(?ms)^```\w*\n(.*?)\n```$', text)):
        blocks += [('code', part)] if n % 2 else [('text', b) for b in re.split(r'\n\s*\n', part) if b.strip()]
    for kind, block in blocks:
        lines = block.strip('\n').split('\n')
        image = re.fullmatch(r'!\[(.*)\]\((\S+)\)', lines[0]) if kind == 'text' else None
        if kind == 'code':
            out.append(code(lines))
        elif image:
            images += 1
            out.append(figure(folder, image[1], image[2], images == 1))
        elif lines[0].startswith('## '):
            slug = re.sub(r'[^a-z0-9]+', '-', lines[0][3:].lower().replace("'", '')).strip('-')
            heads.append((slug, inline(lines[0][3:])))
            out.append(f'<h2 id="{slug}">{heads[-1][1]}</h2>')
        elif lines[0].startswith('- '):
            out.append('<ul>\n' + '\n'.join(f'<li>{inline(l[2:])}</li>' for l in lines) + '\n</ul>')
        elif lines[0].startswith('1. '):
            out.append('<ol>\n' + '\n'.join(f'<li>{inline(l.split(". ", 1)[1])}</li>' for l in lines) + '\n</ol>')
        elif lines[0].startswith('|'):
            out.append(table(lines))
        elif lines[0].startswith('~ '):
            out.append(f'<p class="note">{inline(" ".join(lines)[2:])}</p>')
        else:
            out.append(f'<p>{inline(" ".join(lines))}</p>')
    contents = ''
    if len(heads) >= CONTENTS_FROM:
        items = '\n'.join(f'<li><a href="#{s}">{t}</a></li>' for s, t in heads)
        contents = f'<nav class="contents" aria-label="Contents">\n<details>\n<summary>Contents</summary>\n<ul>\n{items}\n</ul>\n</details>\n</nav>'
    return contents, '\n'.join(out)


def preview(post):
    """One post on the Writing page. The title's link is stretched over the whole preview in the CSS."""
    w, h = size(HERE / post['address'] / post['image'])
    e = {k: html.escape(str(v)) for k, v in post.items()}
    return f'''    <li>
      <h2><a href="writing/{e['address']}/">{e['title']}</a></h2>
      <time datetime="{e['date']}">{e['day']}</time>
      <p>{e['description']}</p>
      <img src="writing/{e['address']}/{e['image']}" alt="" width="{w}" height="{h}" loading="lazy">
    </li>'''


def read_list():
    """The entries of posts.json, newest first. Stops with a plain message if one is wrong."""
    try:
        posts = json.loads((HERE / 'posts.json').read_text('utf-8-sig'))
    except json.JSONDecodeError as e:
        raise SystemExit(f'posts.json, line {e.lineno}: {e.msg}. Check the commas and quotes there and on the line above.')
    seen = set()
    for post in posts:
        name = post.get('title') or post.get('address') or 'an entry'
        for key in ('address', 'title', 'date', 'description', 'image'):
            if not str(post.get(key, '')).strip():
                raise SystemExit(f'posts.json: "{key}" is missing from {name}')
        address = post['address']
        if not re.fullmatch('[a-z0-9-]+', address) or address in seen:
            raise SystemExit(f'posts.json: the address "{address}" must be used once, with only a-z, 0-9 and -')
        seen.add(address)
        try:
            post['day'] = f"{date.fromisoformat(post['date']):%d %B %Y}".lstrip('0')
        except (TypeError, ValueError):
            raise SystemExit(f'posts.json: the date of "{name}" must look like 2026-01-05')
        for file in ('post.md', 'preview.png', post['image']):
            if not (HERE / address / file).exists():
                raise SystemExit(f'writing/{address}/: {file} is missing')
    return sorted(posts, key=lambda p: p['date'], reverse=True)


def main():
    posts = read_list()
    home = HERE.parent / 'index.html'
    old = home.read_text('utf-8')
    if not re.search(r'<!-- posts -->.*<!-- /posts -->', old, re.S):
        raise SystemExit('index.html: the <!-- posts --> and <!-- /posts --> markers are missing')
    template = (HERE / 'template.html').read_text('utf-8')
    for post in posts:
        folder = HERE / post['address']
        contents, body = render(folder, (folder / 'post.md').read_text('utf-8'))
        page = {k: html.escape(str(v)) for k, v in post.items()}
        page.update(author=AUTHOR, url=f'{SITE}writing/{folder.name}/', contents=contents, body=body)
        (folder / 'index.html').write_text(re.sub(r'\{\{(\w+)\}\}', lambda m: page[m[1]], template), 'utf-8')
        print('built', f'writing/{folder.name}/')
    new = '<!-- posts -->\n  <ul class="posts">\n' + '\n'.join(map(preview, posts)) + '\n  </ul>\n  <!-- /posts -->'
    home.write_text(re.sub(r'<!-- posts -->.*?<!-- /posts -->', lambda m: new, old, flags=re.S), 'utf-8')


if __name__ == '__main__':
    main()
