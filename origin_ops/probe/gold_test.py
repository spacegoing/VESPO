from math_verify import parse, verify
golds = ['204', '27', '-3', '\\frac{14}{3}', 'p - q', '\\left( 3, \\frac{\\pi}{2} \\right)']
print("GOLD | parse(gold) -> | verify vs correct boxed answer")
for g in golds:
    gp = parse(g, parsing_timeout=30)
    model = "Let me think... therefore the answer is $\\boxed{" + g + "}$."
    pp = parse(model, parsing_timeout=30)
    print(repr(g), "|", str(gp)[:40], "|", verify(gp, pp, timeout_seconds=30))
