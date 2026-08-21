--!strict
return function(t)
	local Tokenizer = require(game.ServerScriptService.LexiAI.Tokenizer)
	local expect = t.expect

	-- Preserves surface text and one-based inclusive offsets.
	t.test("tokenizes a sentence with positions", function()
		local tokens = Tokenizer.tokenize("I ate a banana today!")
		expect.equal(#tokens, 5)
		expect.equal(tokens[4].text, "banana")
		expect.equal(tokens[4].start, 9)
		expect.equal(tokens[4].finish, 14)
	end)

	-- Hash parity prevents Python/Luau n-gram embedding drift.
	t.test("matches the exported FNV hash", function()
		expect.equal(Tokenizer.hash("^ba"), 1690973608)
	end)

	-- Curly contractions normalize exactly like Python and keep UTF-8 byte offsets.
	t.test("normalizes curly apostrophes", function()
		local tokens = Tokenizer.tokenize("I’m ready")
		expect.equal(#tokens, 2)
		expect.equal(tokens[1].text, "I’m")
		expect.equal(tokens[1].normalized, "i'm")
		expect.equal(tokens[1].start, 1)
		expect.equal(tokens[1].finish, 5)
	end)

	-- Empty and punctuation-only text contains no tokens.
	t.test("handles empty content", function()
		expect.equal(#Tokenizer.tokenize("... !!!"), 0)
	end)
end
