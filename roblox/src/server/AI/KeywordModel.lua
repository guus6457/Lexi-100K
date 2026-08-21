--!strict
-- Neural-network inference only. Training happens in Python; this module is server-safe Luau.
local EncodingService = game:GetService("EncodingService")
local Tokenizer = require(script.Parent.Tokenizer)
local Weights = require(script.Parent.ModelWeights)

local KeywordModel = {}
local config = Weights.config
local tensorBuffers: {[string]: buffer} = {}
local OPEN_PERSON_CONFIDENCE = 0.86
local PERSON_PREVIOUS_MARKERS = {
	with = true, ["for"] = true, called = true, invite = true, invited = true,
	from = true, to = true, by = true,
}
local PERSON_NEXT_MARKERS = {
	played = true, joined = true, sent = true, found = true, bought = true,
	ate = true, baked = true, dropped = true, moved = true, loves = true,
	has = true, invited = true, said = true, asked = true, told = true,
}
local personLabelIndex = table.find(Weights.labels, "PERSON") :: number
local otherLabelIndex = table.find(Weights.labels, "OTHER") :: number

for name, tensor in pairs(Weights.tensors) do
	tensorBuffers[name] = EncodingService:Base64Decode(buffer.fromstring(tensor.data))
end

local function readWeight(name: string, index: number): number
	local tensor = Weights.tensors[name]
	return buffer.readi8(tensorBuffers[name], index) * tensor.scale
end

local function tokenEmbedding(normalized: string): {number}
	local dimension = config.embeddingDim
	local wordId = Weights.vocabulary[normalized] or config.unknownId
	local wordOffset = wordId * dimension
	local buckets = Tokenizer.ngramBuckets(normalized, config.ngramBuckets, config.maxNgrams)
	local vector = table.create(dimension, 0)

	for component = 1, dimension do
		local value = readWeight("wordEmbedding", wordOffset + component - 1)
		if #buckets > 0 then
			local ngramTotal = 0
			for _, bucketId in ipairs(buckets) do
				ngramTotal += readWeight(
					"ngramEmbedding",
					bucketId * dimension + component - 1
				)
			end
			value += ngramTotal / #buckets
		end
		vector[component] = value
	end
	return vector
end

local function markerContains(markers: {[string]: boolean}, value: string?): boolean
	return value ~= nil and markers[value] == true
end

local function isOpenPersonCandidate(tokens: {any}, index: number): boolean
	local token = tokens[index]
	local firstByte = string.byte(token.text, 1)
	if firstByte == nil or firstByte < 65 or firstByte > 90 then
		return false
	end
	if Weights.vocabulary[token.normalized] ~= nil then
		return false
	end
	local previous = if tokens[index - 1] then tokens[index - 1].normalized else nil
	local following = if tokens[index + 1] then tokens[index + 1].normalized else nil
	local afterFollowing = if tokens[index + 2] then tokens[index + 2].normalized else nil
	return markerContains(PERSON_PREVIOUS_MARKERS, previous)
		or markerContains(PERSON_NEXT_MARKERS, following)
		or (following == "is" and afterFollowing == "playing")
end

export type AnalyzedToken = {
	word: string,
	normalized: string,
	start: number,
	finish: number,
	score: number,
	type: string,
	typeConfidence: number,
}

function KeywordModel.analyze(text: string, threshold: number?): any
	assert(type(text) == "string", "text must be a string")
	assert(#text <= 200, "text exceeds the 200-byte limit")
	threshold = threshold or 0.75
	assert(threshold >= 0 and threshold <= 1, "threshold must be between zero and one")

	local tokens = Tokenizer.tokenize(text, config.maxTokens)
	local embeddings = table.create(#tokens)
	for index, token in ipairs(tokens) do
		embeddings[index] = tokenEmbedding(token.normalized)
	end

	local analyzedTokens: {AnalyzedToken} = {}
	local tokenKeywords: {AnalyzedToken} = {}
	local inputWidth = config.embeddingDim * (config.contextRadius * 2 + 1)

	for tokenIndex, token in ipairs(tokens) do
		local hidden = table.create(config.hiddenDim, 0)
		for neuron = 1, config.hiddenDim do
			local value = readWeight("hiddenBias", neuron - 1)
			local inputIndex = 0
			for offset = -config.contextRadius, config.contextRadius do
				local contextVector = embeddings[tokenIndex + offset]
				for component = 1, config.embeddingDim do
					local inputValue = if contextVector then contextVector[component] else 0
					local weightIndex = (neuron - 1) * inputWidth + inputIndex
					value += inputValue * readWeight("hiddenWeight", weightIndex)
					inputIndex += 1
				end
			end
			hidden[neuron] = math.max(0, value)
		end

		local logits = table.create(config.labelCount, 0)
		local maximum = -math.huge
		for labelIndex = 1, config.labelCount do
			local logit = readWeight("outputBias", labelIndex - 1)
			local outputOffset = (labelIndex - 1) * config.hiddenDim
			for neuron = 1, config.hiddenDim do
				logit += hidden[neuron] * readWeight(
					"outputWeight", outputOffset + neuron - 1
				)
			end
			local tokenOutputOffset = (labelIndex - 1) * config.embeddingDim
			for component = 1, config.embeddingDim do
				logit += embeddings[tokenIndex][component] * readWeight(
					"tokenOutputWeight", tokenOutputOffset + component - 1
				)
			end
			logits[labelIndex] = logit
			maximum = math.max(maximum, logit)
		end

		local probabilityTotal = 0
		local probabilities = table.create(config.labelCount, 0)
		for labelIndex = 1, config.labelCount do
			local probability = math.exp(logits[labelIndex] - maximum)
			probabilities[labelIndex] = probability
			probabilityTotal += probability
		end
		local bestLabelIndex = 1
		for labelIndex = 1, config.labelCount do
			probabilities[labelIndex] /= probabilityTotal
			if probabilities[labelIndex] > probabilities[bestLabelIndex] then
				bestLabelIndex = labelIndex
			end
		end
		local fallbackPerson = (bestLabelIndex == 1 or bestLabelIndex == otherLabelIndex)
			and isOpenPersonCandidate(tokens, tokenIndex)
		if fallbackPerson then
			bestLabelIndex = personLabelIndex
		end

		local analyzed: AnalyzedToken = {
			word = token.text,
			normalized = token.normalized,
			start = token.start,
			finish = token.finish,
			score = if fallbackPerson then OPEN_PERSON_CONFIDENCE else 1 - probabilities[1],
			type = Weights.labels[bestLabelIndex],
			typeConfidence = if fallbackPerson
				then OPEN_PERSON_CONFIDENCE
				else probabilities[bestLabelIndex],
		}
		table.insert(analyzedTokens, analyzed)
		if bestLabelIndex > 1 and analyzed.score >= threshold then
			table.insert(tokenKeywords, analyzed)
		end
	end

	-- Convert adjacent token predictions into complete entity spans. The neural model still
	-- exposes every token above, while consumers get "New York" instead of "New" + "York".
	local keywords: {AnalyzedToken} = {}
	for _, tokenKeyword in ipairs(tokenKeywords) do
		local previous = keywords[#keywords]
		local gap = if previous then string.sub(text, previous.finish + 1, tokenKeyword.start - 1) else ""
		if previous and previous.type == tokenKeyword.type and string.match(gap, "^%s+$") then
			previous.finish = tokenKeyword.finish
			previous.word = string.sub(text, previous.start, previous.finish)
			previous.normalized ..= " " .. tokenKeyword.normalized
			-- A span is only as trustworthy as its least-confident token.
			previous.score = math.min(previous.score, tokenKeyword.score)
			previous.typeConfidence = math.min(previous.typeConfidence, tokenKeyword.typeConfidence)
		else
			table.insert(keywords, {
				word = tokenKeyword.word,
				normalized = tokenKeyword.normalized,
				start = tokenKeyword.start,
				finish = tokenKeyword.finish,
				score = tokenKeyword.score,
				type = tokenKeyword.type,
				typeConfidence = tokenKeyword.typeConfidence,
			})
		end
	end

	local primary: AnalyzedToken? = nil
	for _, keyword in ipairs(keywords) do
		if primary == nil or keyword.score > primary.score then
			primary = keyword
		end
	end

	return {
		text = text,
		tokens = analyzedTokens,
		keywords = keywords,
		primaryKeyword = primary,
		keyword = if primary then primary.word else nil,
	}
end

return KeywordModel
