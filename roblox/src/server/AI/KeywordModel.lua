--!strict
-- Neural-network inference only. Training happens in Python; this module is server-safe Luau.
local EncodingService = game:GetService("EncodingService")
local Tokenizer = require(script.Parent.Tokenizer)
local Weights = require(script.Parent.ModelWeights)

local KeywordModel = {}
local config = Weights.config
local tensorBuffers: {[string]: buffer} = {}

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
	local keywords: {AnalyzedToken} = {}
	local primary: AnalyzedToken? = nil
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

		local analyzed: AnalyzedToken = {
			word = token.text,
			normalized = token.normalized,
			start = token.start,
			finish = token.finish,
			score = 1 - probabilities[1],
			type = Weights.labels[bestLabelIndex],
			typeConfidence = probabilities[bestLabelIndex],
		}
		table.insert(analyzedTokens, analyzed)
		if bestLabelIndex > 1 and analyzed.score >= threshold then
			table.insert(keywords, analyzed)
			if primary == nil or analyzed.score > primary.score then
				primary = analyzed
			end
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
