"""SEMANTICS.md §18: the MCP server, driven by a raw JSON-RPC client and by
the official MCP Python SDK (when installed: uv run --with mcp pytest)."""
import json
import pathlib
import shutil
import subprocess
import sys

import pytest

import bayesq
from bayesq import BayesNet

MODELS = pathlib.Path(__file__).resolve().parent.parent / 'site' / 'models'


class Client:
    def __init__(self, *paths):
        self.proc = subprocess.Popen([sys.executable, '-m', 'bayesq', 'mcp', *map(str, paths)],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True)
        self.next_id = 0

    def send(self, message):
        self.proc.stdin.write(json.dumps(message) + '\n')
        self.proc.stdin.flush()

    def raw(self, line):
        self.proc.stdin.write(line + '\n')
        self.proc.stdin.flush()
        return json.loads(self.proc.stdout.readline())

    def request(self, method, params=None):
        self.next_id += 1
        self.send({'jsonrpc': '2.0', 'id': self.next_id, 'method': method, **({'params': params} if params is not None else {})})
        reply = json.loads(self.proc.stdout.readline())
        assert reply['jsonrpc'] == '2.0' and reply['id'] == self.next_id
        return reply

    def call(self, tool, **arguments):
        reply = self.request('tools/call', {'name': tool, 'arguments': arguments})
        assert 'result' in reply, reply
        return reply['result']

    def ok(self, tool, **arguments):
        result = self.call(tool, **arguments)
        assert not result.get('isError'), result['content'][0]['text']
        value = json.loads(result['content'][0]['text'])
        assert result['structuredContent'] == (value if isinstance(value, dict) else {'result': value})
        return value

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)
        return self.proc.stderr.read()


@pytest.fixture
def models(tmp_path):
    for name in ['sprinkler', 'asia', 'kidney_stones', 'flaky_ci', 'medical_test']:
        shutil.copy(MODELS / f'{name}.bn', tmp_path / f'{name}.bn')
    return tmp_path


@pytest.fixture
def client(models):
    c = Client(models)
    reply = c.request('initialize', {'protocolVersion': '2025-06-18', 'capabilities': {},
                                     'clientInfo': {'name': 'test', 'version': '0'}})
    assert reply['result']['protocolVersion'] == '2025-06-18'
    c.send({'jsonrpc': '2.0', 'method': 'notifications/initialized'})
    yield c
    c.close()


def net(name):
    return BayesNet.read_bn(str(MODELS / f'{name}.bn'))


def test_handshake(models):
    c = Client(models)
    reply = c.request('initialize', {'protocolVersion': '1999-01-01', 'capabilities': {},
                                     'clientInfo': {'name': 'test', 'version': '0'}})
    result = reply['result']
    assert result['protocolVersion'] == '2025-11-25'                      # unknown: the newest we speak
    assert result['capabilities'] == {'tools': {}}
    assert result['serverInfo'] == {'name': 'bayesq', 'version': bayesq.__version__}
    c.send({'jsonrpc': '2.0', 'method': 'notifications/initialized'})   # a notification: no answer
    assert c.request('ping')['result'] == {}                             # the next line is ping's answer
    for version in ['2024-11-05', '2025-03-26', '2025-11-25']:
        assert c.request('initialize', {'protocolVersion': version, 'capabilities': {},
                                        'clientInfo': {'name': 't', 'version': '0'}})['result']['protocolVersion'] == version
    assert c.close() == ''                                               # nothing on stderr


def test_tools_are_listed_with_schemas(client):
    tools = {t['name']: t for t in client.request('tools/list')['result']['tools']}
    assert set(tools) == {'list_models', 'describe_model', 'define_model', 'query', 'explain', 'what_to_check',
                          'sensitivity', 'connected', 'identifiable', 'decide'}
    for tool in tools.values():
        assert tool['description'] and tool['inputSchema']['type'] == 'object'
    assert tools['query']['inputSchema']['required'] == ['model', 'query']


def test_list_and_describe(client, models):
    listed = client.ok('list_models')
    assert [m['name'] for m in listed] == ['asia', 'flaky_ci', 'kidney_stones', 'medical_test', 'sprinkler']
    assert listed[-1] == {'name': 'sprinkler', 'variables': 3, 'source': str(models / 'sprinkler.bn')}
    described = client.ok('describe_model', model='sprinkler')
    s = net('sprinkler')
    assert described['variables'] == [{'name': v, 'states': s.states[v], 'parents': s.parents[v]} for v in s.variables]
    assert BayesNet.parse_bn(described['bn']).to_bn() == s.to_bn()
    assert 'hidden' not in described and 'cases' not in described


def test_query(client):
    s = net('sprinkler')
    answer = client.ok('query', model='sprinkler', query='Rain=yes | GrassWet=wet')
    assert answer == {'query': 'Rain=yes | GrassWet=wet', 'answer': pytest.approx(s.P('Rain=yes | GrassWet=wet'))}
    dist = client.ok('query', model='sprinkler', query='Rain, Sprinkler | do(GrassWet=wet)')['answer']
    expected = s.P('Rain, Sprinkler | do(GrassWet=wet)').to_dict()
    assert dist == {', '.join(map(str, k)): pytest.approx(v) for k, v in expected.items()}
    assert client.ok('query', model='kidney_stones', query='Recovered=yes | do(Treatment=A)')['answer'] == \
        pytest.approx(net('kidney_stones').P('Recovered=yes | do(Treatment=A)'))


def test_explain_rank_sensitivity_connected_identifiable(client):
    a = net('asia')
    got = client.ok('explain', model='asia', query='lung=yes | dysp=yes, smoke=yes')
    ref = a.explain('lung=yes', {'dysp': 'yes', 'smoke': 'yes'})
    assert got['contributions'] == {k: pytest.approx(v) for k, v in ref.contributions.items()}
    assert got['text'] == str(ref) and got['unit'] == 'bits' and 'stderr' not in got
    assert got['posterior'] == pytest.approx(ref.posterior) and got['total'] == pytest.approx(ref.total)
    ranked = client.ok('what_to_check', model='asia', query='lung | dysp=yes', candidates=['xray', 'smoke'])
    assert ranked == [{'variable': v, 'bits': pytest.approx(b)}
                      for v, b in a.rank_observations('lung', {'dysp': 'yes'}, candidates=['xray', 'smoke'])]
    sens = client.ok('sensitivity', model='asia', query='lung=yes | dysp=yes', top=3)
    assert sens == [{'parameter': p, 'sensitivity': pytest.approx(v)} for p, v in a.sensitivity('lung=yes | dysp=yes')[:3]]
    s = net('sprinkler')
    assert client.ok('connected', model='sprinkler', x='Rain', y='Sprinkler') == \
        {'d_separated': s.d_separated('Rain', 'Sprinkler'), 'path': s.active_path('Rain', 'Sprinkler')}
    linked = client.ok('connected', model='sprinkler', x='Rain', y='Sprinkler', given=['GrassWet'])
    assert linked == {'d_separated': False, 'path': s.active_path('Rain', 'Sprinkler', given='GrassWet')}
    assert client.ok('identifiable', model='sprinkler', query='GrassWet | do(Rain)') == \
        {'identifiable': True, 'hidden': []}


def test_decide(client):
    k = net('kidney_stones')
    utility = {'Recovered': {'yes': 1}}
    got = client.ok('decide', model='kidney_stones', decision='Treatment', utility=utility)
    ref = k.decide('Treatment', utility)
    assert got['best'] == ref.best and got['expected'] == {str(a): pytest.approx(u) for a, u in ref.expected.items()}
    assert got['worth_observing'] == [{'variable': v, 'value': pytest.approx(x)}
                                      for v, x in k.value_of_information('Treatment', utility)]
    seen = client.ok('decide', model='kidney_stones', decision='Treatment', utility=utility, given='Size=large')
    assert seen['best'] == k.decide('Treatment', utility, {'Size': 'large'}).best


def test_define_model_cases_and_hidden(client):
    bn = ('U: 0, 1\nX: 0, 1\nY: 0, 1\nP(U=1) = 0.5\nP(X=1 | U=0) = 0.2\nP(X=1 | U=1) = 0.8\n'
          'P(Y=1 | U=0, X=0) = 0.1 from 30\nP(Y=1 | U=0, X=1) = 0.5 from 30\n'
          'P(Y=1 | U=1, X=0) = 0.4\nP(Y=1 | U=1, X=1) = 0.9\n')
    defined = client.ok('define_model', name='bow', bn=bn)
    assert defined['name'] == 'bow' and defined['cases'] == {'Y': [30.0, 30.0, None, None]}
    assert {'name': 'bow', 'variables': 3, 'source': 'defined'} in client.ok('list_models')
    model = BayesNet.parse_bn(bn)
    answer = client.ok('query', model='bow', query='Y=1 | X=1')
    assert answer['interval'] == pytest.approx(list(model.interval('Y=1 | X=1')))
    again = client.call('define_model', name='bow', bn=bn)
    assert again['isError'] and 'replace' in again['content'][0]['text']
    assert client.ok('define_model', name='bow', bn=bn, replace=True)['name'] == 'bow'
    assert client.ok('identifiable', model='bow', query='Y | do(X)', hidden=['U']) == \
        {'identifiable': False, 'hidden': ['U']}
    assert client.ok('identifiable', model='bow', query='Y | do(X)')['identifiable'] is True


def test_tool_errors_are_results(client):
    for tool, args, text in [('query', {'model': 'nope', 'query': 'A'}, 'unknown model'),
                             ('query', {'model': 'sprinkler', 'query': 'Snow=yes'}, 'Snow'),
                             ('query', {'model': 'sprinkler', 'query': 'GrassWet=wet | Rain=yes, Sprinkler=on, '
                                                                        'GrassWet=dry'}, 'GrassWet'),
                             ('define_model', {'name': 'bad', 'bn': 'A: 0, 1\nP(A=0) = 2\n'}, 'line 2'),
                             ('explain', {'model': 'sprinkler', 'query': 'Rain | GrassWet=wet'}, 'state')]:
        result = client.call(tool, **args)
        assert result['isError'] is True and text in result['content'][0]['text'], (tool, result)


def test_protocol_errors(client):
    assert client.request('no/such/method')['error']['code'] == -32601
    assert client.request('tools/call', {'name': 'nope', 'arguments': {}})['error']['code'] == -32602
    assert client.request('tools/call', {'name': 'query', 'arguments': {'model': 'sprinkler'}})['error']['code'] == -32602
    assert client.request('tools/call', {'name': 'query', 'arguments': {'model': 'sprinkler', 'query': 3}})['error']['code'] == -32602
    assert client.request('tools/call', {'name': 'query', 'arguments': {'model': 'sprinkler', 'query': 'Rain',
                                                                        'colour': 'red'}})['error']['code'] == -32602
    assert client.request('tools/call', {'name': 'sensitivity', 'arguments': {'model': 'sprinkler', 'query': 'Rain=yes',
                                                                              'top': True}})['error']['code'] == -32602
    assert client.raw('{not json')['error']['code'] == -32700
    assert client.raw('[1, 2]')['error']['code'] == -32600
    assert client.request('ping')['result'] == {}                        # still serving


def test_startup_errors(tmp_path):
    (tmp_path / 'a').mkdir()
    (tmp_path / 'b').mkdir()
    shutil.copy(MODELS / 'sprinkler.bn', tmp_path / 'a' / 'm.bn')
    shutil.copy(MODELS / 'asia.bn', tmp_path / 'b' / 'm.bn')
    result = subprocess.run([sys.executable, '-m', 'bayesq', 'mcp', str(tmp_path / 'a'), str(tmp_path / 'b')],
                            capture_output=True, text=True, input='')
    assert result.returncode == 2 and "'m'" in result.stderr and result.stdout == ''
    (tmp_path / 'bad.bn').write_text('A: 0, 1\nP(A=0) = 2\n')
    result = subprocess.run([sys.executable, '-m', 'bayesq', 'mcp', str(tmp_path / 'bad.bn')],
                            capture_output=True, text=True, input='')
    assert result.returncode == 2 and 'line 2' in result.stderr


def test_with_the_official_sdk(models):
    mcp = pytest.importorskip('mcp')
    import anyio
    from mcp.client.stdio import StdioServerParameters, stdio_client

    async def run():
        params = StdioServerParameters(command=sys.executable, args=['-m', 'bayesq', 'mcp', str(models)])
        async with stdio_client(params) as (read, write):
            async with mcp.ClientSession(read, write) as session:
                info = await session.initialize()
                field = lambda obj, snake, camel: getattr(obj, snake if hasattr(obj, snake) else camel)   # SDK versions differ
                assert field(info, 'server_info', 'serverInfo').name == 'bayesq'
                tools = await session.list_tools()
                assert 'query' in {t.name for t in tools.tools}
                result = await session.call_tool('query', {'model': 'sprinkler', 'query': 'Rain=yes | GrassWet=wet'})
                assert not field(result, 'is_error', 'isError')
                return json.loads(result.content[0].text)['answer']

    assert anyio.run(run) == pytest.approx(net('sprinkler').P('Rain=yes | GrassWet=wet'))
