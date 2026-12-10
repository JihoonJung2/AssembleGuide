// Integration boundary: the phone uses a local experimental judge until the team server contract is available.
// Future server must return detected footprint / class and calibrated overlay, and authoritative verdicts.
window.AssemblyAPI={mode:'local-experimental',judge(ref,cur,expected,accepted){return TopVision.judgeObservation(TopVision.observe(ref,cur),expected,accepted);},mock(observation,expected,accepted){return TopVision.judgeObservation(observation,expected,accepted);}};
