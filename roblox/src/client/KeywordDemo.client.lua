--!strict
-- Lexi v2 UI built with Roblox Foundation, React, ReactRoblox, and BuilderIcons.
local Players = game:GetService("Players")
local ReplicatedStorage = game:GetService("ReplicatedStorage")

local Packages = ReplicatedStorage:WaitForChild("Packages")
local BuilderIcons = require(Packages:WaitForChild("BuilderIcons"))
local Foundation = require(Packages:WaitForChild("Foundation"))
local React = require(Packages:WaitForChild("React"))
local ReactRoblox = require(Packages:WaitForChild("ReactRoblox"))

local analyzeText = ReplicatedStorage:WaitForChild("Remotes"):WaitForChild("AnalyzeText") :: RemoteFunction
local playerGui = Players.LocalPlayer:WaitForChild("PlayerGui")

local Badge = Foundation.Badge
local Button = Foundation.Button
local Empty = Foundation.Empty
local FoundationProvider = Foundation.FoundationProvider
local Text = Foundation.Text
local TextInput = Foundation.TextInput
local View = Foundation.View

local BadgeVariant = Foundation.Enums.BadgeVariant
local ButtonVariant = Foundation.Enums.ButtonVariant
local ControlState = Foundation.Enums.ControlState
local InputSize = Foundation.Enums.InputSize
local Theme = Foundation.Enums.Theme

local CORE_BACKGROUND = Color3.fromHex("#191B1C")
local CORE_SURFACE = Color3.fromHex("#2C2E30")
local CORE_BORDER = Color3.fromHex("#393B3D")
local CORE_TEXT = Color3.fromHex("#FFFFFF")
local CORE_MUTED = Color3.fromHex("#A7A7A7")
local CORE_BLUE = Color3.fromHex("#00A2FF")
local CORE_GREEN = Color3.fromHex("#00E676")

local ENTITY_COLORS: {[string]: Color3} = {
	FOOD = CORE_GREEN,
	GAME = Color3.fromHex("#FF5C5C"),
	ANIMAL = Color3.fromHex("#FFD166"),
	PERSON = CORE_BLUE,
	PLACE = Color3.fromHex("#FF9F40"),
	TIME = Color3.fromHex("#B48CFF"),
	OBJECT = Color3.fromHex("#4DD0E1"),
	ITEM = Color3.fromHex("#FF7EB6"),
	ACTIVITY = Color3.fromHex("#A3E635"),
	EMOTION = Color3.fromHex("#FF6B8A"),
	OTHER = CORE_MUTED,
}

local SUPPORTED_TYPES: {[string]: boolean} = {
	FOOD = true,
	GAME = true,
	ANIMAL = true,
	PERSON = true,
	PLACE = true,
	TIME = true,
	OBJECT = true,
	ITEM = true,
	ACTIVITY = true,
	EMOTION = true,
	OTHER = true,
}

local RANDOM_EXAMPLES = {
	"Alex ate sushi in Tokyo tonight",
	"Maya ordered pizza in Paris today",
	"Sam brought tacos to London yesterday",
	"Jordan found cake at the beach this morning",
	"Riley shared pasta with Alex on Friday",
	"Taylor bought sushi near Amsterdam tonight",
	"Casey ate a burger in Tokyo yesterday",
	"Morgan baked cookies for Jamie today",
	"Avery found an apple at school this afternoon",
	"Quinn ordered a sandwich in Paris tomorrow",
	"Jamie visited Paris on Monday",
	"Charlie moved to London last summer",
	"Robin met Alex in Amsterdam today",
	"Cameron saw Jordan at the airport tonight",
	"Skyler traveled to Tokyo yesterday",
	"Maya will visit Tokyo tomorrow morning",
	"Sam waited at the park on Friday",
	"Riley walked along the beach this evening",
	"Taylor arrived in Paris at noon",
	"Morgan left London at midnight",
	"I played Minecraft after school",
	"Want to join BedWars tonight",
	"The Fortnite update looks awesome",
	"My dog is sleeping",
	"A fox ran through the park",
	"The rabbit ate my carrot",
	"My keyboard stopped working",
	"I left my camera on the table",
	"Someone took my bicycle",
	"I earned a new badge",
	"Put the potion in your backpack",
	"The sword and shield are mine",
	"Coding makes me happy",
	"We went swimming yesterday",
	"Racing was exciting",
	"I feel really confused",
	"The dark room made me scared",
	"After running I felt tired",
	"Alex played Roblox with Riley on Friday",
	"My dog stole a cookie from Jordan",
	"Tomorrow Sam will bring the camera",
	"I lost my ticket near the stadium",
	"Quinn bought sushi at the mall",
	"The laptop is inside the backpack",
	"Please wait a moment",
	"How are you doing",
	"Please wait for me",
	"That sounds really good",
	"We should try again",
	"Can you hear me",
}

assert(#RANDOM_EXAMPLES == 50, "Lexi's random prompt library must contain exactly 50 examples")
local promptRandom = Random.new()

type Keyword = {
	word: string,
	normalized: string,
	start: number,
	finish: number,
	type: string,
	typeConfidence: number,
}

type Analysis = {
	text: string,
	keywords: {Keyword},
}

local function colorStyle(color: Color3, transparency: number?): any
	return {
		Color3 = color,
		Transparency = transparency or 0,
	}
end

local function fontStyle(size: number): any
	return {
		Font = Enum.Font.BuilderSansMedium,
		FontSize = size,
		LineHeight = 1.1,
	}
end

local function escapeRichText(value: string): string
	local escaped = value:gsub("&", "&amp;"):gsub("<", "&lt;"):gsub(">", "&gt;"):gsub('"', "&quot;")
	return escaped
end

local function supportedKeywords(keywords: {Keyword}?): {Keyword}
	local result = {}
	for _, keyword in ipairs(keywords or {}) do
		if SUPPORTED_TYPES[keyword.type] then
			table.insert(result, keyword)
		end
	end
	return result
end

local function highlightedText(text: string, keywords: {Keyword}): string
	local pieces = {}
	local cursor = 1
	for _, keyword in ipairs(keywords) do
		table.insert(pieces, escapeRichText(string.sub(text, cursor, keyword.start - 1)))
		local word = escapeRichText(string.sub(text, keyword.start, keyword.finish))
		local color = ENTITY_COLORS[keyword.type]
		table.insert(pieces, string.format(
			'<font color="#%02X%02X%02X"><b>%s</b></font>',
			math.round(color.R * 255),
			math.round(color.G * 255),
			math.round(color.B * 255),
			word
		))
		cursor = keyword.finish + 1
	end
	table.insert(pieces, escapeRichText(string.sub(text, cursor)))
	return table.concat(pieces)
end

local function KeywordNode(props: {
	keyword: Keyword,
	layoutOrder: number,
	selected: boolean,
	onActivated: () -> (),
}): React.ReactElement
	local keyword = props.keyword
	local categoryColor = ENTITY_COLORS[keyword.type]
	local hovered, setHovered = React.useState(false)
	local confidence = math.clamp(math.floor(keyword.typeConfidence * 100 + 0.5), 0, 100)

	local function onStateChanged(state)
		setHovered(
			state == ControlState.Hover
				or state == ControlState.Pressed
				or state == ControlState.Selected
				or state == ControlState.SelectedPressed
		)
	end

	return React.createElement(View, {
		LayoutOrder = props.layoutOrder,
		Size = UDim2.new(0.5, -6, 0, 54),
		backgroundStyle = colorStyle(categoryColor, if props.selected then 0.68 elseif hovered then 0.76 else 0.88),
		cornerRadius = UDim.new(0, 10),
		stroke = {
			Color = categoryColor,
			Thickness = if hovered or props.selected then 2 else 1,
			Transparency = if hovered or props.selected then 0.05 else 0.45,
		},
		padding = {
			left = UDim.new(0, 12),
			right = UDim.new(0, 12),
			top = UDim.new(0, 7),
			bottom = UDim.new(0, 7),
		},
		layout = {
			FillDirection = Enum.FillDirection.Vertical,
			Padding = UDim.new(0, 2),
			SortOrder = Enum.SortOrder.LayoutOrder,
		},
		selection = { Selectable = true },
		onStateChanged = onStateChanged,
		onActivated = props.onActivated,
		testId = `--lexi-keyword-{string.lower(keyword.type)}`,
	}, {
		Word = React.createElement(Text, {
			LayoutOrder = 1,
			Size = UDim2.new(1, 0, 0, 18),
			Text = keyword.word,
			TextXAlignment = Enum.TextXAlignment.Left,
			fontStyle = fontStyle(15),
			textStyle = colorStyle(CORE_TEXT),
		}),
		Metadata = React.createElement(Text, {
			LayoutOrder = 2,
			Size = UDim2.new(1, 0, 0, 15),
			Text = string.format("%s  ·  %d%%", keyword.type, confidence),
			TextXAlignment = Enum.TextXAlignment.Left,
			fontStyle = fontStyle(12),
			textStyle = colorStyle(categoryColor),
		}),
	})
end

local function App(): React.ReactElement?
	local inputText, setInputText = React.useState("Alex ate sushi in Tokyo tonight")
	local analysis, setAnalysis = React.useState(nil :: Analysis?)
	local selectedKeyword, setSelectedKeyword = React.useState(nil :: Keyword?)
	local errorText, setErrorText = React.useState(nil :: string?)
	local isLoading, setIsLoading = React.useState(false)

	local trackedKeywords = supportedKeywords(if analysis then analysis.keywords else nil)

	local randomize = React.useCallback(function()
		local nextText = inputText
		for _ = 1, 5 do
			local candidate = RANDOM_EXAMPLES[promptRandom:NextInteger(1, #RANDOM_EXAMPLES)]
			if candidate ~= inputText then
				nextText = candidate
				break
			end
		end
		setInputText(nextText)
		setAnalysis(nil)
		setSelectedKeyword(nil)
		setErrorText(nil)
	end, { inputText })

	local submit = React.useCallback(function()
		if isLoading then return end
		setIsLoading(true)
		setSelectedKeyword(nil)
		setErrorText(nil)

		task.spawn(function()
			local ok, result = pcall(function()
				return analyzeText:InvokeServer(inputText)
			end)
			if not ok then
				setAnalysis(nil)
				setErrorText("The server could not analyze this message.")
			elseif not result.ok then
				setAnalysis(nil)
				setErrorText(`Server response: {tostring(result.error)}`)
			else
				setAnalysis(result :: Analysis)
			end
			setIsLoading(false)
		end)
	end, { inputText, isLoading })

	local keywordNodes = {}
	for index, keyword in ipairs(trackedKeywords) do
		keywordNodes[`Keyword_{index}`] = React.createElement(KeywordNode, {
			keyword = keyword,
			layoutOrder = index,
			selected = selectedKeyword == keyword,
			onActivated = function()
				setSelectedKeyword(if selectedKeyword == keyword then nil else keyword)
			end,
		})
	end

	local resultText = "Analyze a message to see categorized entities."
	if errorText then
		resultText = escapeRichText(errorText)
	elseif analysis then
		resultText = highlightedText(analysis.text, trackedKeywords)
		if selectedKeyword then
			local confidence = math.clamp(math.floor(selectedKeyword.typeConfidence * 100 + 0.5), 0, 100)
			resultText ..= string.format(
				'\n<font color="#A7A7A7" size="14">Selected: <b>%s</b>  ·  %s  ·  %d%%  ·  characters %d–%d</font>',
				escapeRichText(selectedKeyword.word),
				selectedKeyword.type,
				confidence,
				selectedKeyword.start,
				selectedKeyword.finish
			)
		end
	end

	return React.createElement("ScreenGui", {
		Name = "LexiDemo",
		DisplayOrder = 20,
		IgnoreGuiInset = true,
		ResetOnSpawn = false,
		ZIndexBehavior = Enum.ZIndexBehavior.Sibling,
	}, {
		Backdrop = React.createElement("Frame", {
			Name = "Backdrop",
			Size = UDim2.fromScale(1, 1),
			BackgroundColor3 = Color3.fromRGB(0, 0, 0),
			BackgroundTransparency = 0.3,
			BorderSizePixel = 0,
		}, {
			Panel = React.createElement(View, {
				Name = "Panel",
				AnchorPoint = Vector2.new(0.5, 0.5),
				Position = UDim2.fromScale(0.5, 0.5),
				Size = UDim2.new(0.9, 0, 0, 580),
				backgroundStyle = colorStyle(CORE_BACKGROUND, 0.15),
				cornerRadius = UDim.new(0, 12),
				stroke = { Color = CORE_BORDER, Thickness = 1, Transparency = 0.15 },
				padding = 24,
				layout = {
					FillDirection = Enum.FillDirection.Vertical,
					Padding = UDim.new(0, 12),
					SortOrder = Enum.SortOrder.LayoutOrder,
				},
				sizeConstraint = {
					MinSize = Vector2.new(350, 560),
					MaxSize = Vector2.new(680, 600),
				},
				testId = "--lexi-foundation-panel",
			}, {
				Header = React.createElement(View, {
					LayoutOrder = 1,
					Size = UDim2.new(1, 0, 0, 40),
					layout = {
						FillDirection = Enum.FillDirection.Horizontal,
						HorizontalFlex = Enum.UIFlexAlignment.SpaceBetween,
						VerticalAlignment = Enum.VerticalAlignment.Center,
						SortOrder = Enum.SortOrder.LayoutOrder,
					},
				}, {
					Brand = React.createElement(View, {
						LayoutOrder = 1,
						Size = UDim2.fromScale(1, 1),
						layout = {
							FillDirection = Enum.FillDirection.Horizontal,
							Padding = UDim.new(0, 10),
							VerticalAlignment = Enum.VerticalAlignment.Center,
							SortOrder = Enum.SortOrder.LayoutOrder,
						},
					}, {
						Title = React.createElement(Text, {
							LayoutOrder = 1,
							AutomaticSize = Enum.AutomaticSize.XY,
							Text = "Lexi v2",
							fontStyle = fontStyle(23),
							textStyle = colorStyle(CORE_TEXT),
						}),
						Status = React.createElement(Badge, {
							LayoutOrder = 2,
							text = "On-Server",
							variant = BadgeVariant.Success,
							testId = "--lexi-server-status",
						}),
					}),
				}),
				Subtitle = React.createElement(Text, {
					LayoutOrder = 2,
					Size = UDim2.new(1, 0, 0, 20),
					Text = "Server-side entity intelligence · 11 entity types",
					TextXAlignment = Enum.TextXAlignment.Left,
					TextWrapped = true,
					fontStyle = fontStyle(14),
					textStyle = colorStyle(CORE_MUTED),
				}),
				Input = React.createElement(TextInput, {
					LayoutOrder = 3,
					text = inputText,
					label = "Message",
					placeholder = "Try: Alex ate sushi in Tokyo tonight",
					size = InputSize.Large,
					width = UDim.new(1, 0),
					isDisabled = isLoading,
					iconTrailing = {
						name = BuilderIcons.Icon.TwoArrowsSpinClockwise,
						onActivated = randomize,
					},
					onChanged = setInputText,
					onReturnPressed = submit,
					testId = "--lexi-input",
				}),
				Analyze = React.createElement(Button, {
					LayoutOrder = 4,
					text = if isLoading then "Analyzing on server…" else "Analyze with Lexi",
					size = InputSize.Large,
					variant = ButtonVariant.Emphasis,
					width = UDim.new(1, 0),
					isDisabled = isLoading,
					onActivated = submit,
					testId = "--lexi-analyze",
				}),
				AnalysisLabel = React.createElement(Text, {
					LayoutOrder = 5,
					Size = UDim2.new(1, 0, 0, 18),
					Text = "ANALYSIS",
					TextXAlignment = Enum.TextXAlignment.Left,
					fontStyle = fontStyle(12),
					textStyle = colorStyle(CORE_MUTED),
				}),
				Output = React.createElement(View, {
					LayoutOrder = 6,
					Size = UDim2.new(1, 0, 0, 70),
					backgroundStyle = colorStyle(CORE_SURFACE),
					cornerRadius = UDim.new(0, 10),
					stroke = { Color = CORE_BORDER, Thickness = 1, Transparency = 0.3 },
					padding = { left = UDim.new(0, 14), right = UDim.new(0, 14) },
				}, {
					Text = React.createElement(Text, {
						Size = UDim2.fromScale(1, 1),
						Text = resultText,
						RichText = true,
						TextWrapped = true,
						TextXAlignment = Enum.TextXAlignment.Left,
						TextYAlignment = Enum.TextYAlignment.Center,
						fontStyle = fontStyle(16),
						textStyle = colorStyle(if errorText then Color3.fromHex("#FF6B6B") else CORE_TEXT),
					}),
				}),
				EntitiesLabel = React.createElement(Text, {
					LayoutOrder = 7,
					Size = UDim2.new(1, 0, 0, 18),
					Text = if analysis then `ENTITIES  ·  {#trackedKeywords}` else "ENTITIES",
					TextXAlignment = Enum.TextXAlignment.Left,
					fontStyle = fontStyle(12),
					textStyle = colorStyle(CORE_MUTED),
				}),
				Entities = React.createElement(View, {
					LayoutOrder = 8,
					Size = UDim2.new(1, 0, 0, 140),
					ClipsDescendants = true,
					backgroundStyle = colorStyle(CORE_SURFACE, 0.35),
					cornerRadius = UDim.new(0, 10),
					padding = 10,
				}, if analysis and #trackedKeywords > 0 then {
					Scroll = React.createElement("ScrollingFrame", {
						Size = UDim2.fromScale(1, 1),
						AutomaticCanvasSize = Enum.AutomaticSize.Y,
						BackgroundTransparency = 1,
						BorderSizePixel = 0,
						CanvasSize = UDim2.fromOffset(0, 0),
						ScrollBarImageColor3 = CORE_MUTED,
						ScrollBarImageTransparency = 0.35,
						ScrollBarThickness = 4,
						ScrollingDirection = Enum.ScrollingDirection.Y,
					}, {
						Grid = React.createElement("UIGridLayout", {
							CellPadding = UDim2.fromOffset(10, 10),
							CellSize = UDim2.new(0.5, -7, 0, 54),
							SortOrder = Enum.SortOrder.LayoutOrder,
						}),
						Nodes = React.createElement(React.Fragment, nil, keywordNodes),
					}),
				} else {
					Empty = React.createElement(Empty, {
						AnchorPoint = Vector2.new(0.5, 0.5),
						Position = UDim2.fromScale(0.5, 0.5),
						Size = UDim2.new(1, -20, 1, -20),
						icon = {
							name = BuilderIcons.Icon.TagSparkle,
							size = Foundation.Enums.IconSize.Medium,
						},
						text = if analysis then "No keywords found" else "No analysis yet",
						testId = "--lexi-empty",
					}),
				}),
			}),
		}),
	})
end

local host = Instance.new("Folder")
host.Name = "LexiFoundationRoot"
host.Parent = playerGui

local root = ReactRoblox.createRoot(host)
root:render(React.createElement(FoundationProvider, {
	theme = Theme.Dark,
}, {
	App = React.createElement(App),
}))
