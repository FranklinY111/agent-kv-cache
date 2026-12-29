"""Route to ordered TRACE skills, never to a stored solution or its arguments."""
import re
from data import groups, refs, split
from retrieve import Index, norm


class SkillRouter:
    def __init__(self, dev_ids=None):
        allowed = set(split()[0])
        if dev_ids is not None:
            if not set(dev_ids) <= allowed:
                raise ValueError('Training IDs must be in the development set')
            allowed = set(dev_ids)
        dev = refs(allowed)
        corpus = groups()
        # A static ID -> spoken name lexicon lets calendar IDs be verified
        # through a new simulator lookup. Never reuse a previous route.
        self.labels = {v['id']: a['kwargs']['location'] for r in dev.values() for t in r['turns']
                       for a, v in zip(t['calls'], t['expected_results'])
                       if a['name'] == 'get_location_id_by_location_name'}
        names = {a['kwargs']['location'] for r in dev.values() for t in r['turns']
                 for a in t['calls'] if a['name'] == 'get_location_id_by_location_name'}
        self.place = re.compile('|'.join(sorted(names, key=lambda x: (-len(x), x))))
        self.rows = list(dict.fromkeys(
            (norm(text), tuple(turn['skills'])) for k, r in dev.items() for v in corpus[k]
            for text, turn in zip(v['user_turns'], r['turns'], strict=True)))
        self.index = Index([self.mask(x) for x, _ in self.rows])

    def mask(self, text):
        return self.place.sub('地点', re.sub(r'\d+(?:\.\d+)?', '数', norm(text)))

    def route(self, text):
        q = norm(text)
        scores = self.index.query(self.mask(text))
        best, skills = max(((score, self.rows[i][1]) for i, score in scores.items()
                            if self.rows[i][0] != q), default=(0., ()))
        return skills if best >= .25 else (), best
