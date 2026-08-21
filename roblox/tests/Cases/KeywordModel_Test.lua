--!strict
return function(t)
	local KeywordModel = require(game.ServerScriptService.LexiAI.KeywordModel)
	local expect = t.expect

	-- The motivating example identifies banana as its primary keyword.
	t.test("finds banana", function()
		local result = KeywordModel.analyze("I ate a banana today")
		expect.truthy(result.primaryKeyword)
		expect.equal(result.primaryKeyword.normalized, "banana")
		expect.equal(result.primaryKeyword.start, 9)
		expect.equal(result.primaryKeyword.finish, 14)
	end)

	-- A short unseen phrasing still identifies the known food rather than the verb.
	t.test("finds pizza in a short phrase", function()
		local result = KeywordModel.analyze("i eat pizza")
		expect.equal(result.keyword, "pizza")
		expect.equal(#result.keywords, 1)
	end)

	-- Time and place are keywords while the movement verb remains ordinary text.
	t.test("finds time and place without selecting went", function()
		local result = KeywordModel.analyze("today i went to the park")
		expect.equal(#result.keywords, 2)
		expect.equal(result.keywords[1].normalized, "today")
		expect.equal(result.keywords[2].normalized, "park")
	end)

	-- Adjacent tokens with one entity type are exposed as one consumer-facing span.
	t.test("merges a multi-word place", function()
		local result = KeywordModel.analyze("we will visit new york tomorrow")
		expect.equal(#result.keywords, 2)
		expect.equal(result.keywords[1].normalized, "new york")
		expect.equal(result.keywords[1].type, "PLACE")
		expect.equal(result.keywords[1].word, "new york")
	end)

	-- Guus is deliberately absent from training; casing and context must identify it.
	t.test("recognizes an unseen capitalized person from context", function()
		local result = KeywordModel.analyze("Guus played Roblox with Riley on Friday", 0.75)
		local found = false
		for _, keyword in ipairs(result.keywords) do
			if keyword.word == "Guus" and keyword.type == "PERSON" then
				found = true
			end
		end
		expect.equal(found, true)
	end)

	-- Empty input is valid and produces an empty result.
	t.test("handles empty input", function()
		local result = KeywordModel.analyze("")
		expect.equal(#result.tokens, 0)
		expect.falsy(result.primaryKeyword)
	end)

	-- Server contract prevents unbounded work from client input.
	t.test("rejects oversized text", function()
		expect.throws(function()
			KeywordModel.analyze(string.rep("a", 201))
		end)
	end)
end
