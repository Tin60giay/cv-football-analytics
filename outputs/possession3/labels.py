# Visual audit from sample.py. A cyan, B orange, C contest, D dead, ? uncertain.
labels={
151:'DDDDD DDDDD ?AAAA AAAAA AAAAA AAAAA AAAAA ??C?? DDDDD DDDDD',
157:'DDDDD DDDDD D???? ??CCC ?ACCA BBBBB BBBBB BBBBC C?BBB BBBBB',
163:'ACCAA ACCAA C??BB BBBCC CCCCC C??AA AAAAA A?CCC CC??? ?????',
170:'AAAAA AAAA? CC?AA AAAAA AAAAA C?C?D DDDDD DDDDD DDDDD DDDDD',
136:'DDDD? D?CCC C?BBB ??DDD DDDDD DDDDD',
139:'D?AAA AAAAA CAA?A A?DDD DDDDD DDDDD',
145:'DDDDD D?AAA AAAAA AAAAA AAA?? ???BB'}
labels={s:v.upper().replace(' ','') for s,v in labels.items()}
assert all(len(v)==(50 if s>=151 else 30) for s,v in labels.items())

