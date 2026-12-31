import contextlib
import io
import json
import unittest
from unittest.mock import patch

from wan_room import (DEFAULT_ROOM, RoomSession, choose_local_proposer, compose_scene, fit_scene,
                      parse_utterances, propose_utterances, reaction_responses)
from wan_dit_chat import Settings, main


class FakeReadout:
    def __init__(self, selection=0):
        self.selection = selection
        self.calls = []

    def ask(self, scene, candidates, settings, question, progress):
        self.calls.append((scene, candidates, question))
        return {'answer': candidates[self.selection] if self.selection is not None else None,
                'scores': [], 'margin': 0.1, 'seed_agreement': 1.0,
                'peak_cuda_allocated_gib': 0.0, 'peak_cuda_reserved_gib': 0.0}

    def tokenizer(self, prompt, truncation=False):
        return type('Tokens', (), {'input_ids': prompt.split()})()


class RoomTests(unittest.TestCase):
    def test_room_setup_includes_exact_current_question(self):
        scene = compose_scene(DEFAULT_ROOM, 'What is the nature of water?')
        self.assertIn('quiet living room', scene)
        self.assertIn('What is the nature of water?', scene)
        self.assertIn('conversation partner as they listen', scene)
        for response in reaction_responses():
            self.assertNotIn(response.event, scene)

    def test_reaction_mode_no_fabricated_speech(self):
        session, fake = RoomSession(), FakeReadout(2)
        r = session.turn('Hello.', reaction_responses(), fake, Settings(), lambda _: True)
        self.assertEqual(r['selected_response'], reaction_responses()[2].text)
        self.assertEqual(r['candidate_source'], 'fixed_reaction_bank')
        self.assertEqual(r['response_kind'], 'nonverbal_reaction')
        self.assertEqual(len(fake.calls[0][1]), 4)

    def test_history_and_abstention(self):
        session, fake = RoomSession(), FakeReadout(0)
        session.turn('First', reaction_responses(), fake, Settings(), lambda _: True)
        fake.selection = None
        r = session.turn('Second', reaction_responses(), fake, Settings(), lambda _: True)
        self.assertIn('First', fake.calls[-1][0])
        self.assertIsNone(r['selected_response'])
        self.assertIsNone(session.history[-1][1])
        session.turn('Third', reaction_responses(), fake, Settings(), lambda _: True)
        self.assertEqual(len(session.history), 2)
        session.reset()
        self.assertEqual(session.history, [])

    def test_history_trimming_does_not_remove_current(self):
        rs = reaction_responses()
        history = [('very long old turn', rs[0]), ('second', rs[1])]
        scene, retained = fit_scene(DEFAULT_ROOM, 'newest', history, rs,
                                    lambda s: 'very long old turn' not in s)
        self.assertEqual(retained, 1)
        self.assertIn('second', scene)
        self.assertIn('newest', scene)
        with self.assertRaises(ValueError):
            fit_scene(DEFAULT_ROOM, 'newest', history, rs, lambda s: False)

    def test_proposed_text_ranked_not_generated_by_wan(self):
        responses = parse_utterances({'utterances': ['Water is liquid.', 'Water is rock.', 'I am unsure.']})
        self.assertTrue(all('speaks calmly and says' in r.event for r in responses))
        fake = FakeReadout(1)
        r = RoomSession().turn('Water?', responses, fake, Settings(), lambda _: True, proposer='local')
        self.assertEqual(r['selected_response'], 'Water is rock.')
        self.assertEqual(r['candidate_source'], 'local_ollama_proposer')
        self.assertEqual(r['response_kind'], 'proposed_utterance')
        self.assertEqual(r['proposer_model'], 'local')

    def test_proposer_validation(self):
        for obj in ({}, {'utterances': ['x', 'X']}, {'utterances': ['x', 2]},
                    {'utterances': ['x', 'a' * 221]}, {'utterances': ['1', '2', '3', '4', '5']}):
            with self.subTest(obj=obj), self.assertRaises(ValueError):
                parse_utterances(obj)

    def test_auto_proposer_never_downloads(self):
        def tags(req, timeout):
            self.assertEqual(req.full_url, 'http://127.0.0.1:11434/api/tags')
            return io.BytesIO(json.dumps({'models': [
                {'name': 'nomic-embed-text', 'size': 100},
                {'name': 'small-chat', 'size': 300},
                {'name': 'medium-chat', 'size': 500},
                {'name': 'large-chat', 'size': 10 * 2**30}]}).encode())
        self.assertEqual(choose_local_proposer(tags), 'small-chat')

    def test_local_proposer_request_and_unload(self):
        captured = {}
        def request(req, timeout):
            captured.update({'url': req.full_url, 'body': json.loads(req.data), 'timeout': timeout})
            return io.BytesIO(json.dumps({'message': {'content': json.dumps({'utterances': ['A', 'B']})}}).encode())
        result = propose_utterances('local-model', 'Hello', [], DEFAULT_ROOM, request_fn=request)
        self.assertEqual(len(result), 2)
        self.assertEqual(captured['url'], 'http://127.0.0.1:11434/api/chat')
        self.assertEqual(captured['body']['keep_alive'], 0)
        self.assertEqual(captured['body']['model'], 'local-model')
        self.assertIn('Hello', captured['body']['messages'][-1]['content'])

    def test_cli_room_question_only(self):
        fake = FakeReadout(0)
        with patch('wan_dit_chat.resolve_model', return_value='fake'), patch('wan_dit_chat.WanReadout', return_value=fake), \
             contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main(['room', '--question', 'Hello', '--json']), 0)
        result = json.loads(out.getvalue())
        self.assertEqual(result['selected_response'], reaction_responses()[0].text)
        self.assertEqual(fake.calls[0][2], 'Hello')


if __name__ == '__main__':
    unittest.main()
